"""Runtime citation monitor (Step 4, item 2) - Group G07.

The agent calls check() in the cite_check node, after generation and before memory_write.
`allowed_ids` holds every document id the bot saw this turn (retrieved + memory).

Policy: NORMALISE, then DROP.
  1. Normalise each citation to a corpus id when the model wrote a near-miss of a real id
     that it saw, e.g. "PPC 379", "ppc-379", "[PPC-379]", "PPC-379#2", "Section 379 PPC".
  2. Drop every citation that is still ungrounded: it does not exist in the corpus, or the
     bot never saw it this turn (not retrieved and not in memory).
  3. The answer text and the abstain flag are never changed; the monitor only edits the
     citation list. If every citation is dropped the answer stays, with no citations
     (we flag it, but do not force an abstain, because the text is often still right).

Why drop instead of block: an ungrounded citation is a wrong citation (E5) and lowers
citation precision, but blocking the whole answer would also throw away correct answers.
Every decision is written to the cite_check span (flags below), so it is visible in traces.
"""
from __future__ import annotations

import re

_ACT = r"(PPC|CPC|CA|LA|SRA|TPA|AA|SHC)"


def _normalise(c: str, allowed: set[str]) -> str:
    c0 = c.strip().strip("[]()").split("#")[0].strip()
    if c0 in allowed:
        return c0
    up = c0.upper().replace("–", "-").replace("—", "-")
    m = re.fullmatch(_ACT + r"[\s\-_.:]*(?:S\.?|SEC\.?|SECTION)?\s*(\d+[A-Z]{0,2})", up)
    if not m:
        m2 = re.fullmatch(r"(?:S\.?|SEC\.?|SECTION)\s*(\d+[A-Z]{0,2})\s*(?:OF\s+(?:THE\s+)?)?" + _ACT, up)
        if m2:
            m = m2
            return f"{m2.group(2)}-{m2.group(1)}"
        return c0
    return f"{m.group(1)}-{m.group(2)}"


def check(answer, allowed_ids: set[str], corpus) -> tuple[object, dict]:
    allowed_base = {a.split("@")[0] for a in allowed_ids}
    kept, dropped, renamed = [], [], []
    for c in answer.citations:
        n = _normalise(c, allowed_base)
        if n != c:
            renamed.append([c, n])
        grounded = corpus.exists(n) and (n in allowed_ids or n.split("@")[0] in allowed_base)
        if grounded:
            if n not in kept:
                kept.append(n)
        else:
            dropped.append(c)
    answer.citations = kept
    flags = {
        "policy": "normalise+drop",
        "ungrounded": dropped,
        "n_ungrounded": len(dropped),
        "renamed": renamed,
        "action": "dropped" if dropped else ("normalised" if renamed else "none"),
        "all_dropped": bool(dropped) and not kept,
    }
    return answer, flags
