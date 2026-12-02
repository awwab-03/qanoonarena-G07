#!/usr/bin/env bash
# Collect every finished run and rebuild all report numbers (Steps 4-6).
#   bash scripts/finalize.sh            (needs HF login for the pull; runs on a laptop, no GPU)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-python}
HF_TOKEN=${HF_TOKEN:-$(cat ~/.cache/huggingface/token 2>/dev/null)} "$PY" scripts/hfsync.py pull
mkdir -p report submission
# Two Kaggle sessions sometimes ran the same job; keep only the trace whose run_id matches the
# results manifest (the copy whose results files we keep), move the other copy aside.
"$PY" - <<'PYEOF'
import json, pathlib, shutil
root = pathlib.Path(".")
aside = root / "traces_duplicates"; aside.mkdir(exist_ok=True)
keep = {json.loads(p.read_text())["run_id"] for p in (root / "results").glob("G07*_s*.json")}
for t in (root / "traces").glob("*.jsonl"):
    if t.stem not in keep:
        shutil.move(str(t), aside / t.name); print("duplicate trace moved aside:", t.name)
PYEOF
echo "== practice set (dev) ==";            "$PY" -m harness.summarize --group G07 --split dev | tee report/summary_dev.txt
"$PY" -m harness.summarize --group G07 --split dev --latex > report/table_2x2.tex
echo "== memory experiment (G07X) ==";      "$PY" -m harness.summarize --group G07X --split dev | tee report/summary_ablation.txt
"$PY" scripts/dashboard.py --group G07 --split dev  --out report/dashboard.html
"$PY" scripts/dashboard.py --group G07 --split test --out report/dashboard_test.html
"$PY" scripts/draft_errors.py --group G07 --n 60 --out ERRORS.csv
"$PY" -m harness.trace_export --group G07 --split dev
"$PY" -m harness.trace_export --group G07 --split test
ls -la results | wc -l
