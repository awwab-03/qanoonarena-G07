"""Read-only index over the fixed QanoonArena corpus, used by the M3 timeline memory.

It answers small lookup questions that the memory needs when it links what the user said
to law nodes in its graph:

  * which corpus Act a phrase such as "Pakistan Penal Code, 1860" or "PPC" refers to;
  * whether "section 489F of the PPC" exists in the documents (-> doc id PPC-489F);
  * the dated amendment history of a section (from its official amendment notes);
  * which section titles match a described topic ("a matter about theft of ...");
  * which Sindh High Court judgment a case name / case number refers to, and its date.

Nothing here searches document text and nothing here is written to memory by itself:
the memory decides what to keep (see m3_temporal.py and MEMORY.md).
"""
from __future__ import annotations

import ast
import re
from functools import lru_cache

from harness.common import Corpus, norm_text

_WORD = re.compile(r"[a-z0-9]+")
_STOP = set(
    "a an and are as at be by for from has have in is it its of on or that the this to was were which with "
    "what who whom whose shall any such may under section sections act code etc my me i about matter "
    "deals deal provide provides does do how when where whether law".split()
)
YEAR = re.compile(r"\b(1[89]\d\d|20[0-4]\d)\b")

# Short names people use for the seven Acts in the corpus.
ACT_ALIASES = {
    "PPC": ["pakistan penal code", "penal code", "ppc"],
    "CPC": ["code of civil procedure", "civil procedure code", "cpc"],
    "CA": ["contract act"],
    "LA": ["limitation act"],
    "SRA": ["specific relief act"],
    "TPA": ["transfer of property act"],
    "AA": ["arms act"],
}
# Phrases that name a law, used to spot laws that are NOT in the corpus.
_LAW_NAME = re.compile(
    r"((?:[A-Z][\w’'&.\-]*\s+|of\s+|the\s+|and\s+|for\s+|\(\w+\)\s+){0,8}"
    r"(?:Act|Ordinance|Code|Order|Rules|Regulations|Constitution))\s*,?\s*(\d{4})?"
)
_SECTION = re.compile(r"\b(?:section|sec\.?|s\.)\s*(\d+[A-Za-z]{0,2})\b", re.I)


def tokens(text: str) -> list[str]:
    return [t for t in _WORD.findall(norm_text(text)) if t not in _STOP]


class LawIndex:
    def __init__(self, corpus: Corpus | None = None):
        self.corpus = corpus or Corpus()
        self.acts: dict[str, str] = {}                  # short -> full name
        self.by_section: dict[tuple[str, str], str] = {}  # (short, "489F") -> doc id
        self.titles: list[tuple[str, set[str], str, str]] = []  # (doc_id, title tokens, norm title, act)
        self.cases: list[tuple[str, str, str]] = []      # (doc_id, norm case no, norm title)
        for d in self.corpus.docs.values():
            if d.kind == "statute":
                short = d.meta.get("act_short", d.doc_id.split("-")[0])
                self.acts[short] = d.meta.get("act", short)
                self.by_section[(short, str(d.meta.get("section", "")).upper())] = d.doc_id
                tt = set(tokens(d.title))
                if tt:
                    self.titles.append((d.doc_id, tt, norm_text(d.title), short))
            else:
                m = re.search(r"\(([^()]*)\)\s*$", d.title)
                caseno = _compact(m.group(1)) if m else ""
                self.cases.append((d.doc_id, caseno, norm_text(d.title)))

    # ------------------------------------------------------------ acts and sections
    def acts_in(self, text: str) -> list[tuple[int, str]]:
        """(position, short) for every corpus Act named in the text."""
        low = text.lower()
        out = []
        for short, names in ACT_ALIASES.items():
            for n in names:
                if len(n) <= 3:   # abbreviations must be written in capitals: 'PPC', 'CPC'
                    out += [(m.start(), short) for m in re.finditer(r"\b" + n.upper() + r"\b", text)]
                else:
                    out += [(m.start(), short) for m in re.finditer(r"\b" + re.escape(n) + r"\b", low)]
        # "Code of Criminal Procedure" is not the CPC in this corpus, so it never matches here
        return sorted(set(out))

    def missing_laws(self, text: str) -> list[str]:
        """Names of laws mentioned in the text that are not among the seven corpus Acts."""
        clean = text
        for names in ACT_ALIASES.values():      # blank out the corpus Acts first
            for n in names:
                if len(n) > 3:
                    clean = re.sub(r"(?i)\b" + re.escape(n) + r"\b", " " * len(n), clean)
        out = []
        for m in _LAW_NAME.finditer(clean):
            name = re.sub(r"^(?:(?:the|of|and|for)\s+)+", "", m.group(1).strip(), flags=re.I).strip()
            words = name.split()
            caps = [w for w in words[:-1] if w[:1].isupper() and w.lower() not in ("the", "this", "that", "which")]
            if len(words) < 2 or not caps:
                continue
            out.append(name + (f", {m.group(2)}" if m.group(2) else ""))
        return out

    def section_refs(self, text: str, default_act: str | None = None) -> list[dict]:
        """Every 'section N of <Act>' in the text, resolved to a doc id when it exists."""
        acts = self.acts_in(text)
        refs = []
        for m in _SECTION.finditer(text):
            sec = m.group(1).upper()
            act = None
            after = [a for p, a in acts if 0 <= p - m.end() <= 90]
            before = [a for p, a in acts if 0 <= m.start() - p <= 120]
            if after:
                act = after[0]
            elif before:
                act = before[-1]
            elif len({a for _, a in acts}) == 1:
                act = acts[0][1]
            else:
                act = default_act
            between = text[m.end(): m.end() + 90]
            foreign = None
            if not after:
                fm = self.missing_laws(between)
                if fm and between.lower().lstrip(" ,").startswith(("of the", "of", "in the", "under the")):
                    foreign = fm[0]
            doc = self.by_section.get((act, sec)) if act and not foreign else None
            refs.append({"section": sec, "act": act, "doc_id": doc, "foreign_act": foreign,
                         "pos": m.start()})
        return refs

    def doc_ids_in(self, text: str) -> list[str]:
        """Explicit ids typed by the user, e.g. 'PPC-379' or 'SHC-140894'."""
        return [x for x in re.findall(r"\b([A-Z]{2,4}-\d+[A-Z]{0,2})\b", text) if self.corpus.exists(x)]

    # ------------------------------------------------------------ amendment timeline
    @lru_cache(maxsize=4096)
    def amendments(self, doc_id: str) -> tuple[tuple[int | None, str], ...]:
        """[(year, note)] for a section, in the order of the official notes."""
        d = self.corpus.get(doc_id)
        notes = (d.meta.get("amended_by") or []) if d else []
        out = []
        for n in notes:
            ys = [int(y) for y in YEAR.findall(n)]
            out.append((max(ys) if ys else None, n.strip()))
        return tuple(out)

    def latest_amendment(self, doc_id: str) -> tuple[int, str] | None:
        am = [(y, n) for y, n in self.amendments(doc_id) if y]
        if not am:
            return None
        y = max(a[0] for a in am)
        return y, next(n for yy, n in am if yy == y)

    # ------------------------------------------------------------ topic -> section titles
    def match_titles(self, text: str, act: str | None = None, k: int = 3) -> list[tuple[float, str]]:
        """Sections whose title is (almost) fully contained in the text. Highest score first."""
        tt = set(tokens(text))
        nt = norm_text(text)
        scored = []
        for doc_id, title_toks, ntitle, short in self.titles:
            if act and short != act:
                continue
            if len(title_toks) == 1 and ntitle not in nt:
                continue
            cov = len(title_toks & tt) / len(title_toks)
            if cov < 0.75:
                continue
            exact = 1.0 if ntitle in nt else 0.0
            scored.append((round(cov * 2 + exact + 0.1 * len(title_toks), 3), doc_id))
        scored.sort(reverse=True)
        return scored[:k]

    # ------------------------------------------------------------ judgments
    def match_case(self, text: str) -> list[str]:
        out = []
        for m in re.finditer(r"\(([^()]{3,60})\)", text):
            key = _compact(m.group(1))
            out += [d for d, c, _ in self.cases if c and c == key]
        if not out:
            nt = norm_text(text)
            for d, _, title in self.cases:
                head = title.split("(")[0].strip()
                if len(head) > 12 and head in nt:
                    out.append(d)
        return list(dict.fromkeys(out))

    def case_facts(self, doc_id: str) -> dict:
        d = self.corpus.get(doc_id)
        if not d:
            return {}
        m = d.meta
        try:
            cited = ast.literal_eval(m.get("cited_sections") or "[]")
        except (ValueError, SyntaxError):
            cited = []
        return {"title": d.title, "court": m.get("court", ""), "date": m.get("date", ""),
                "outcome": m.get("outcome", ""), "outcome_quote": (m.get("outcome_quote") or "")[:300],
                "cited_sections": list(cited)}

    def describe(self, doc_id: str) -> str:
        d = self.corpus.get(doc_id)
        if not d:
            return doc_id
        if d.kind == "statute":
            return f"{d.meta.get('act', '')}, section {d.meta.get('section', '')}: {d.title}"
        return d.title


def _compact(s: str) -> str:
    return re.sub(r"[^a-z0-9/]", "", s.lower())


_INDEX: dict[int, LawIndex] = {}


def get_index(corpus: Corpus | None = None) -> LawIndex:
    """One shared index per process (the corpus is fixed)."""
    key = 0
    if key not in _INDEX:
        _INDEX[key] = LawIndex(corpus)
    return _INDEX[key]
