"""Draft ERRORS.csv (Step 4.5): pick failed turns from the dev results and propose an error code.

    python scripts/draft_errors.py --group G07 --n 60 --out ERRORS.csv

For each failed turn (correct = 0) it reads the gold record, the bot's answer
(results/*.pred.jsonl) and what was retrieved / in memory, and proposes a code with simple
rules. The rules are only a first pass: every row was then checked by hand against the
trace (memory_read / retrieve / generate spans) and corrected where needed.

  E8  reply was not valid JSON (parse_ok = 0)
  E6  answered when the gold says abstain
  E7  abstained although the answer was in the documents
  E2  amendment question (T4) answered with the wrong year / an older amendment
  E3  memory-dependent turn and the needed section was neither retrieved nor in memory (M0)
  E4  memory-dependent turn, the right section was in memory, but the answer used another one
  E1  the gold document was not among the documents the bot saw
  E5  the gold document was seen but the bot cited a different / unsupported one
"""
from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from harness.common import read_jsonl  # noqa: E402


def classify(row, gold, pred, cfg):
    ans = pred["answer"]
    gc = set(gold.get("citations") or [])
    seen = set(pred.get("allowed_ids") or [])
    cites = set(ans.get("citations") or [])
    fam = row["family"]
    if row["parse_ok"] == "0":
        return "E8", "", "reply was not valid JSON"
    if gold.get("memory_dependent") and not (gc & seen) and not gold.get("abstain"):
        code = "E3" if cfg.startswith("M0") else "E4"
        sec = "E7" if ans.get("abstain") else ("E5" if cites else "")
        return code, sec, f"needed turn {gold.get('depends_on_turns')}; gold {sorted(gc)} never seen; {'said not sure' if ans.get('abstain') else 'answered ' + str(sorted(cites) or 'without citation')}"
    import re as _re
    if fam == "T2" and cfg.startswith("M3") and _re.search(r"no provisions|not (explicitly )?(listed|mentioned|specified)", ans.get("answer", ""), _re.I):
        return "E4", "", "memory said 'Provisions considered: none listed' (empty corpus metadata) and the model trusted it over the judgment text"
    if gold.get("abstain") and not ans.get("abstain"):
        sec = "E5" if cites else ""
        return "E6", sec, f"answered instead of abstaining; cited {sorted(cites) or 'nothing'}"
    if not gold.get("abstain") and ans.get("abstain"):
        sec = "E1" if not (gc & seen) else ""
        return "E7", sec, f"said not sure; gold {sorted(gc)} {'was' if gc & seen else 'was not'} in the documents seen"
    if fam == "T4":
        if gc & seen:
            return "E2", ("E5" if cites - gc else ""), f"wrong amendment year; expected {gold['answer_keywords']}"
        return ("E3" if cfg.startswith("M0") else "E4"), "E1", "section named in an earlier turn was lost"
    if gold.get("memory_dependent"):
        if not (gc & seen):
            return ("E3" if cfg.startswith("M0") else "E4"), "E1", f"fact from turn {gold.get('depends_on_turns')} not used; gold {sorted(gc)} never seen"
        if not (cites & gc):
            code = "E5" if cfg.startswith("M0") else "E4"
            return code, ("E5" if code == "E4" else ""), f"gold {sorted(gc)} was available but bot cited {sorted(cites) or 'nothing'}"
    if not (gc & seen):
        return "E1", ("E5" if cites else ""), f"gold {sorted(gc)} not retrieved; bot cited {sorted(cites) or 'nothing'}"
    if not (cites & gc):
        return "E5", "", f"gold {sorted(gc)} was retrieved but bot cited {sorted(cites) or 'nothing'}"
    return "E5", "", f"right citation but answer missed keywords {gold.get('answer_keywords')}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="G07")
    ap.add_argument("--split", default="dev")
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--out", default="ERRORS.csv")
    a = ap.parse_args()
    sessions = {s["session_id"]: s for s in read_jsonl(ROOT / "harness/data" / f"{a.split}.jsonl")}
    by_cfg = defaultdict(list)
    for fp in sorted((ROOT / "results").glob(f"{a.group}_*_{a.split}_s*.csv")):
        preds = {(p["session_id"], p["turn"]): p
                 for p in (json.loads(l) for l in open(str(fp)[:-4] + ".pred.jsonl"))}
        for r in csv.DictReader(open(fp)):
            if r["correct"] == "1":
                continue
            gold = sessions[r["session_id"]]["turns"][int(r["turn"]) - 1]["gold"]
            code, sec, note = classify(r, gold, preds[(r["session_id"], int(r["turn"]))], r["config"])
            by_cfg[r["config"]].append([r["config"], r["seed"], r["session_id"], r["turn"], code, sec, note, r["family"]])
    # spread the sample: equal share per version, then round-robin over question types
    rng = random.Random(13)
    picked = []
    share = max(1, a.n // max(1, len(by_cfg)))
    for cfg, rows in sorted(by_cfg.items()):
        rng.shuffle(rows)
        seen_s, first, repeat = set(), [], []
        for r in rows:   # prefer different conversations; repeats of the same one (other seeds) last
            (repeat if r[2] in seen_s else first).append(r)
            seen_s.add(r[2])
        rows = first + repeat
        fams = defaultdict(list)
        for r in reversed(rows):
            fams[r[7]].append(r)
        out = []
        while len(out) < share and any(fams.values()):
            for f in sorted(fams):
                if fams[f] and len(out) < share:
                    out.append(fams[f].pop())
        picked += out
    picked = picked[: a.n]
    with open(a.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["config", "seed", "session_id", "turn", "code", "secondary_code", "note"])
        for r in picked:
            w.writerow(r[:7])
    counts = defaultdict(int)
    for r in picked:
        counts[(r[0], r[4])] += 1
    print(f"wrote {len(picked)} rows to {a.out}; failed turns per version:",
          {c: len(v) for c, v in by_cfg.items()})
    print(dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
