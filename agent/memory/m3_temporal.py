"""M3: Temporal graph memory (Group G07).

The memory of one conversation is a small directed graph whose edges carry time:

    (matter)   --occurred_on-->  (date 2025-03-03)        valid from turn 1, until corrected
    (matter)   --involves----->  (party "my neighbour")
    (matter)   --about-------->  (topic "theft of a mobile phone")
    (topic)    --matches------>  (law PPC-379)            title of the section matches the topic
    (user)     --asked_about-->  (law PPC-489F)           the user named the section
    (law)      --amended_by--->  (amendment "Ord. 85 of 2002")   year=2002   (official notes)
    (user)     --asked_about-->  (case SHC-140894)        decided_on=2019-04-23
    (user)     --asked_about-->  (missing "section 714 of the PPC")   not in the documents

Every edge records the turn it was learned in (`since`) and, when the user corrects it,
the turn it stopped being true (`until`). Corrections never delete: the old edge is
closed and the new one is opened, so the bot can still say "you first said 3 March".

Law nodes are linked to the official amendment notes of the fixed corpus, so the bot can
tell which amendments were made before or after the date of the user's matter
("what applied when").

What is NEVER written: retrieved document text, search results, the bot's own answers
(only its *grounded* citations are kept, as a weak 'discussed' edge), and small talk.

Read: the graph is rendered as short text lines in priority order (law nodes the question is
about > matter facts > earlier laws/cases > other notes), cut to `memory_budget_tokens`.
The ids of laws/cases shown in memory are returned as `doc_ids` and their Act + section +
title words go into `retrieval_hint` so the fixed BM25 retriever finds the right section.

Switches for the Step 5 memory experiment (environment variables, default = full M3):
    QA_M3_LINK=0      do not link topics / names to corpus law nodes (pure dated user facts)
    QA_M3_BUDGET=N    use at most N memory tokens (smaller than the fixed 768 cap)
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field

from harness.common import norm_text

from .base import Memory, MemoryRead
from .law_index import get_index

MONTHS = {m: i for i, m in enumerate(
    "january february march april may june july august september october november december".split(), 1)}
MON3 = {k[:3]: v for k, v in MONTHS.items()}
_MON = r"(jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sep(?:t(?:ember)?)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)"
DATE_PATTERNS = [
    (re.compile(r"\b(\d{1,2})(?:st|nd|rd|th)?\s+(?:of\s+)?" + _MON + r",?\s+(\d{4})\b", re.I), "dmy"),
    (re.compile(r"\b" + _MON + r"\s+(\d{1,2})(?:st|nd|rd|th)?,?\s+(\d{4})\b", re.I), "mdy"),
    (re.compile(r"\b(\d{4})-(\d{2})-(\d{2})\b"), "iso"),
    (re.compile(r"\b(\d{1,2})[/.](\d{1,2})[/.](\d{4})\b"), "num"),   # dd/mm/yyyy (Pakistani usage)
]
CORRECTION = re.compile(r"\b(sorry|actually|correction|i meant|i mean|mistake|wrong|not\b.*\bbut|instead|rather)\b", re.I)
PARTY = re.compile(
    r"(?:other person involved is|person involved was|it was|done by|accused is|against|complaint against|"
    r"the other party is|opposite party is)\s+((?:my|our|a|the)\s+[a-z\-]+(?:\s+[a-z\-]+)?|[A-Z][a-z]+(?:\s+[A-Z][a-z]+){0,2})",
    re.I)
TOPICS = [re.compile(r"(?:a matter about|matter of|case about|problem about|issue about|dispute about)\s+(.+?)(?:\.\s|\.$|$|,\s*it happened)", re.I),
          re.compile(r"help with\s+(.+?)(?:\.\s|\.$|$|,\s*it happened)", re.I)]
NOTE_CUES = re.compile(r"\b(witness|saw|messages?|receipt|agreement|paid|rs\.?|rupees|police|fir|court|notice|"
                       r"settle|lawyer|contract|signed|loan|rent|property|land|shop|house|car|phone)\b", re.I)


def _norm_date(m: re.Match, kind: str) -> str | None:
    try:
        if kind == "dmy":
            d, mon, y = int(m.group(1)), MON3[m.group(2).lower()[:3]], int(m.group(3))
        elif kind == "mdy":
            mon, d, y = MON3[m.group(1).lower()[:3]], int(m.group(2)), int(m.group(3))
        elif kind == "iso":
            y, mon, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
        else:
            d, mon, y = int(m.group(1)), int(m.group(2)), int(m.group(3))
        if not (1 <= mon <= 12 and 1 <= d <= 31 and 1800 <= y <= 2100):
            return None
        return f"{y:04d}-{mon:02d}-{d:02d}"
    except (KeyError, ValueError):
        return None


def find_dates(text: str) -> list[tuple[int, str, bool]]:
    """(position, ISO date, negated) for every date; negated = written as 'not 3 March'."""
    out = []
    for pat, kind in DATE_PATTERNS:
        for m in pat.finditer(text):
            iso = _norm_date(m, kind)
            if iso:
                neg = bool(re.search(r"\bnot\s+(?:on\s+)?(?:the\s+)?$", text[max(0, m.start() - 12):m.start()], re.I))
                out.append((m.start(), iso, neg))
    seen, uniq = set(), []
    for p, d, n in sorted(out):
        if d not in seen:
            seen.add(d)
            uniq.append((p, d, n))
    return uniq


@dataclass
class Edge:
    src: str
    rel: str
    dst: str
    since: int                       # turn the fact was learned
    until: int | None = None         # turn it was corrected (None = still true)
    attrs: dict = field(default_factory=dict)

    @property
    def live(self) -> bool:
        return self.until is None


class TimelineGraph:
    """A tiny typed graph with time-stamped edges (enough for one conversation)."""

    def __init__(self):
        self.nodes: dict[str, dict] = {"matter": {"type": "matter"}, "user": {"type": "user"}}
        self.edges: list[Edge] = []
        self.default_act: str | None = None

    def add_node(self, key: str, **attrs) -> None:
        self.nodes.setdefault(key, {}).update(attrs)

    def live(self, src: str | None = None, rel: str | None = None) -> list[Edge]:
        return [e for e in self.edges if e.live and (src is None or e.src == src) and (rel is None or e.rel == rel)]

    def add_edge(self, src, rel, dst, turn, replace=False, **attrs) -> tuple[Edge, list[Edge]]:
        """Add an edge. With replace=True, close the live edges of the same (src, rel) first."""
        closed = []
        for e in self.live(src, rel):
            if e.dst == dst:
                e.attrs.update(attrs)
                return e, closed
        if replace:
            for e in self.live(src, rel):
                e.until = turn
                closed.append(e)
        e = Edge(src, rel, dst, turn, None, attrs)
        self.edges.append(e)
        return e, closed

    def history(self, src: str, rel: str) -> list[Edge]:
        return [e for e in self.edges if e.src == src and e.rel == rel]


class TemporalGraphMemory(Memory):
    code = "M3"
    backend = None
    seed = 13

    def __init__(self):
        self.graphs: dict[str, TimelineGraph] = {}
        self.link = os.environ.get("QA_M3_LINK", "1") != "0"
        b = os.environ.get("QA_M3_BUDGET")
        self.budget_override = int(b) if b else None
        self._idx = None

    @property
    def idx(self):
        if self._idx is None:
            self._idx = get_index()
        return self._idx

    def reset(self, session_id):
        self.graphs[session_id] = TimelineGraph()

    # ================================================================== WRITE
    def write(self, session_id, turn, user_msg, answer, state):
        g = self.graphs.setdefault(session_id, TimelineGraph())
        written: list[dict] = []
        is_corr = bool(CORRECTION.search(user_msg))

        # 1. dates of the matter (a correction closes the old date edge)
        dates = find_dates(user_msg)
        new_dates = [d for _, d, neg in dates if not neg]
        if new_dates:
            had = bool(g.live("matter", "occurred_on"))
            replace = is_corr or had
            e, closed = g.add_edge("matter", "occurred_on", "date:" + new_dates[0], turn, replace=replace)
            g.add_node("date:" + new_dates[0], type="date", value=new_dates[0])
            written.append({"edge": "matter-occurred_on->" + new_dates[0], "turn": turn,
                            "corrects": [c.dst[5:] for c in closed]})
            for d in new_dates[1:]:
                g.add_edge("matter", "mentions_date", "date:" + d, turn)
                written.append({"edge": "matter-mentions_date->" + d, "turn": turn})

        # 2. parties
        for m in PARTY.finditer(user_msg):
            party = m.group(1).strip().rstrip(".,")
            if party.lower().split()[0] in ("my", "our", "a", "the") or party[0].isupper():
                e, closed = g.add_edge("matter", "involves", "party:" + party.lower(), turn, replace=is_corr)
                g.add_node("party:" + party.lower(), type="party", value=party)
                written.append({"edge": "matter-involves->" + party, "turn": turn})

        # 3. Acts named (remember the Act in focus for later 'section 10' with no Act)
        acts = self.idx.acts_in(user_msg)
        if acts:
            g.default_act = acts[-1][1]

        # 4. sections named by the user (law nodes + amendment timeline)
        refs = self.idx.section_refs(user_msg, g.default_act)
        named_laws = []
        for r in refs:
            if r["doc_id"] and self.link:
                key = "law:" + r["doc_id"]
                g.add_node(key, type="law", doc_id=r["doc_id"])
                named_laws.append(key)
            elif r["doc_id"]:
                key = f"lawref:{r['act']}-{r['section']}"
                g.add_node(key, type="lawref", act=r["act"], section=r["section"])
                named_laws.append(key)
            else:
                act_name = r["foreign_act"] or (self.idx.acts.get(r["act"]) if r["act"] else None) or "an unnamed Act"
                key = f"missing:{r['section']}|{act_name}"
                g.add_node(key, type="missing", section=r["section"], act=act_name)
                named_laws.append(key)
        for key in named_laws:
            replace = is_corr and len(named_laws) == 1
            e, closed = g.add_edge("user", "asked_about", key, turn, replace=replace)
            written.append({"edge": "user-asked_about->" + key, "turn": turn,
                            "corrects": [c.dst for c in closed]})
        for ident in self.idx.doc_ids_in(user_msg):
            if self.link:
                g.add_node("law:" + ident, type="law", doc_id=ident)
                g.add_edge("user", "asked_about", "law:" + ident, turn)
                written.append({"edge": "user-asked_about->" + ident, "turn": turn})

        # 5. laws that are not in the documents at all
        for name in self.idx.missing_laws(user_msg):
            if not any(name.split(",")[0] in k for k in g.nodes):
                key = "missingact:" + name
                g.add_node(key, type="missing_act", name=name)
                g.add_edge("user", "asked_about", key, turn)
                written.append({"edge": "user-asked_about->" + key, "turn": turn})

        # 6. court cases
        if self.link:
            for cid in self.idx.match_case(user_msg)[:2]:
                g.add_node("case:" + cid, type="case", doc_id=cid, **self.idx.case_facts(cid))
                g.add_edge("user", "asked_about", "case:" + cid, turn)
                written.append({"edge": "user-asked_about->case:" + cid, "turn": turn})

        # 7. the topic of the matter, linked to matching section titles
        tm = next((m for m in (p.search(user_msg) for p in TOPICS) if m), None)
        if tm and not refs:
            topic = tm.group(1).strip().rstrip(".")
            if 3 <= len(topic) <= 200:
                e, closed = g.add_edge("matter", "about", "topic:" + topic, turn, replace=True)
                g.add_node("topic:" + topic, type="topic", value=topic)
                written.append({"edge": "matter-about->" + topic, "turn": turn})
                if self.link:
                    for score, did in self.idx.match_titles(topic, k=6):
                        g.add_node("law:" + did, type="law", doc_id=did)
                        g.add_edge("topic:" + topic, "matches", "law:" + did, turn, score=score)

        # 8. other short case facts worth keeping (evidence, witnesses, settlement attempts)
        if (not tm and not refs and "?" not in user_msg and len(user_msg) < 300
                and (NOTE_CUES.search(user_msg) or (new_dates and turn <= 2))):
            key = f"note:{turn}"
            g.add_node(key, type="note", value=user_msg.strip())
            g.add_edge("matter", "has_note", key, turn)
            written.append({"edge": "matter-has_note", "turn": turn, "value": user_msg.strip()[:120]})

        # 9. the bot's grounded citations, as a weak 'discussed' edge (never the answer text)
        if self.link and answer is not None and not getattr(answer, "abstain", False):
            for c in (getattr(answer, "citations", None) or [])[:3]:
                base = c.split("@")[0]
                if self.idx.corpus.exists(base):
                    g.add_node("law:" + base, type="law", doc_id=base)
                    g.add_edge("bot", "discussed", "law:" + base, turn)
        return written

    # ================================================================== READ
    def _law_lines(self, doc_id: str, as_of: str | None, focus: bool) -> list[str]:
        idx = self.idx
        lines = [f"- Law node [{doc_id}] {idx.describe(doc_id)}."]
        am = idx.amendments(doc_id)
        if am:
            latest = idx.latest_amendment(doc_id)
            dated = sorted([a for a in am if a[0]], key=lambda a: a[0])
            if focus:
                hist = "; ".join(f"{y}: {_short(n, 110)}" for y, n in dated[-6:])
                lines.append(f"  Amendment timeline of {doc_id} (official notes, oldest to newest): {hist}.")
            if latest:
                lines.append(f"  Most recent amendment of {doc_id}: year {latest[0]}, by: {_short(latest[1], 220)}")
            if as_of and dated:
                y = int(as_of[:4])
                before = [a[0] for a in dated if a[0] <= y]
                after = [a[0] for a in dated if a[0] > y]
                lines.append(f"  On {as_of}: amendments already made: {', '.join(map(str, before)) or 'none'}; "
                             f"made later: {', '.join(map(str, after)) or 'none'}.")
        elif focus:
            lines.append(f"  {doc_id} has no amendment notes in the documents (not amended).")
        return lines

    def read(self, session_id, query, budget_tokens, count_tokens) -> MemoryRead:
        g = self.graphs.setdefault(session_id, TimelineGraph())
        idx = self.idx
        if self.budget_override:
            budget_tokens = min(budget_tokens, self.budget_override)

        prio: list[tuple[int, int, str]] = []   # (priority, order, line): lower priority number = kept first
        ids: list[str] = []
        hint: list[str] = []
        items: list[dict] = []
        order = 0

        def add(p, line):
            nonlocal order
            prio.append((p, order, line))
            order += 1

        q_acts = [a for _, a in idx.acts_in(query)]
        q_act = q_acts[-1] if q_acts else None
        q_dates = [d for _, d, neg in find_dates(query) if not neg]
        matter_date = next((e.dst[5:] for e in g.live("matter", "occurred_on")), None)
        as_of = q_dates[0] if q_dates else matter_date

        # --- laws the CURRENT question names (resolved against the graph's law nodes)
        q_refs = idx.section_refs(query, q_act or g.default_act)
        q_laws = []
        if self.link:
            q_laws = [r["doc_id"] for r in q_refs if r["doc_id"]] + idx.doc_ids_in(query)
            for r in q_refs:
                if not r["doc_id"]:
                    act_name = r["foreign_act"] or (idx.acts.get(r["act"]) if r["act"] else None)
                    if act_name:
                        add(0, f"- Section {r['section']} of the {act_name} is NOT in the DOCUMENTS "
                               f"(no such provision in the corpus).")
            for name in idx.missing_laws(query):
                add(0, f"- The {name} is NOT one of the Acts in the DOCUMENTS.")

        # --- laws the user named EARLIER (the T4 'this section' case)
        earlier = []
        for e in g.live("user", "asked_about"):
            n = g.nodes.get(e.dst, {})
            earlier.append((e, n))
        refers_back = bool(re.search(r"\b(this|that|the same|it|its|above|earlier|mentioned)\b", query, re.I))
        for e, n in reversed(earlier):
            t = n.get("type")
            if t == "law":
                did = n["doc_id"]
                focus = not q_laws and refers_back
                if did not in q_laws:
                    add(1 if focus else 3, f"- Turn {e.since}: user named section {did}.")
                    for ln in self._law_lines(did, as_of, focus=focus):
                        add(1 if focus else 3, ln)
                    ids.append(did)
                    hint.append(_law_hint(idx, did) if focus else "")
            elif t == "lawref":
                add(1, f"- Turn {e.since}: user named section {n['section']} of the {idx.acts.get(n['act'], n['act'])}.")
                hint.append(f"{idx.acts.get(n['act'], n['act'])} section {n['section']}")
            elif t == "missing":
                add(1, f"- Turn {e.since}: user asked about section {n['section']} of the {n['act']}; "
                       f"it is NOT in the DOCUMENTS.")
            elif t == "missing_act":
                add(1, f"- Turn {e.since}: user mentioned the {n['name']}, which is NOT in the DOCUMENTS.")
            elif t == "case":
                did = n["doc_id"]
                cites = ", ".join(n.get("cited_sections") or []) or "none listed"
                add(1, f"- Turn {e.since}: user asked about case [{did}] {n.get('title', '')}, "
                       f"{n.get('court', '')}, decided {n.get('date', '')}. Outcome: {n.get('outcome', '') or 'not recorded'}. "
                       f"Provisions considered: {cites}.")
                if n.get("outcome_quote"):
                    add(2, f"  Closing words of [{did}]: \"{_short(n['outcome_quote'], 260)}\"")
                ids.append(did)
                hint.append(_short(n.get("title", ""), 80))
            items.append({"edge": f"user-asked_about->{e.dst}", "since": e.since})

        # --- cases and section titles named in the CURRENT question
        if self.link:
            seen_cases = {n.get("doc_id") for _, n in earlier if n.get("type") == "case"}
            for cid in idx.match_case(query)[:2]:
                if cid in seen_cases:
                    continue
                f = idx.case_facts(cid)
                cites = ", ".join(f.get("cited_sections") or []) or "none listed"
                add(0, f"- Case named in this question: [{cid}] {f.get('title', '')}, {f.get('court', '')}, decided "
                       f"{f.get('date', '')}. Outcome: {f.get('outcome', '') or 'not recorded'}. Provisions considered: {cites}.")
                if f.get("outcome_quote"):
                    add(2, f"  Closing words of [{cid}]: \"{_short(f['outcome_quote'], 260)}\"")
                ids.append(cid)
                items.append({"case": cid, "from": "question"})
            if not q_refs and not g.live("matter", "about"):
                tm = idx.match_titles(query, act=q_act, k=1)
                if tm and tm[0][0] >= 3.0:
                    did = tm[0][1]
                    add(2, f"- Section whose title matches this question: [{did}] {idx.describe(did)}.")
                    ids.append(did)
                    hint.append(_law_hint(idx, did))

        # --- laws named in the current question get their timeline too (focus)
        for did in q_laws:
            for ln in self._law_lines(did, as_of, focus=True):
                add(0, ln)
            ids.append(did)
            items.append({"law": did, "from": "question"})

        # --- the matter: topic, date (with corrections), parties
        for e in g.live("matter", "about"):
            topic = g.nodes[e.dst]["value"]
            add(1, f"- Turn {e.since}: the user's matter is about \"{topic}\".")
            items.append({"edge": "matter-about", "value": topic, "since": e.since})
            matches = sorted(g.live(e.dst, "matches"), key=lambda x: -x.attrs.get("score", 0))
            if q_act:
                matches = [m for m in matches if m.dst.startswith(f"law:{q_act}-")] or matches
            for m in matches[:3]:
                did = m.dst[4:]
                add(1, f"  Section whose title matches this matter: [{did}] {idx.describe(did)}.")
                ids.append(did)
            if matches:
                hint.append(_law_hint(idx, matches[0].dst[4:]))
            else:
                hint.append(topic)
        for e in g.history("matter", "occurred_on"):
            if e.live:
                prev = [x.dst[5:] for x in g.history("matter", "occurred_on") if not x.live]
                extra = f" (corrected at turn {e.since}; earlier said {', '.join(prev)} - no longer valid)" if prev else ""
                add(1, f"- The matter happened on {e.dst[5:]}{extra}.")
                items.append({"edge": "matter-occurred_on", "value": e.dst[5:], "since": e.since})
        for e in g.live("matter", "involves"):
            add(2, f"- Turn {e.since}: other party is {g.nodes[e.dst]['value']}.")
        for e in g.live("matter", "mentions_date"):
            add(3, f"- Turn {e.since}: date also mentioned: {e.dst[5:]}.")
        for e in g.live("matter", "has_note"):
            add(4, f"- Turn {e.since}: user said: \"{_short(g.nodes[e.dst]['value'], 160)}\"")
        for e in g.live("bot", "discussed")[-2:]:
            did = e.dst[4:]
            if did not in ids:
                add(4, f"- Turn {e.since}: the assistant cited [{did}] {idx.describe(did)}.")
                ids.append(did)

        # --- keep by priority within the budget, then print in reading order
        kept, used = [], 0
        for p, o, line in sorted(prio):
            t = count_tokens(line) + 1
            if used + t > budget_tokens:
                continue
            kept.append((o, line))
            used += t
        text = "\n".join(line for _, line in sorted(kept))
        shown = set(re.findall(r"\[([A-Z]{2,4}-[0-9A-Z]+)\]", text))
        doc_ids = [d for d in dict.fromkeys(ids) if d in shown]
        hint_text = " ".join(h for h in dict.fromkeys(hint) if h)[:400]
        return MemoryRead(text=text, doc_ids=doc_ids, items=items[:20], retrieval_hint=hint_text)


def _short(s: str, n: int) -> str:
    s = re.sub(r"\s+", " ", s).strip()
    return s if len(s) <= n else s[: n - 3].rstrip() + "..."


def _law_hint(idx, doc_id: str) -> str:
    d = idx.corpus.get(doc_id)
    if not d or d.kind != "statute":
        return ""
    return f"{d.meta.get('act', '')} section {d.meta.get('section', '')} {d.title}"
