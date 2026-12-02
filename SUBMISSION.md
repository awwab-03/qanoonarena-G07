# G07 submission — what is where

| Item (assignment) | File / link |
| --- | --- |
| Step 1 questions / review | `contrib/G07.jsonl`, `review/G07.csv` |
| Step 2 memory | `agent/memory/m3_temporal.py`, `agent/memory/law_index.py`, `MEMORY.md` |
| Step 3 training | `scripts/train_sft.py`, `MODEL_CARD.md`, adapter https://huggingface.co/AwwabAamir/qanoonarena-G07-A1 (hash `a17e86fd11d7`) |
| Step 4 traces | `submission/G07_traces.jsonl.gz` (all runs), `_dev`, `_test`; `submission/G07X_traces.jsonl.gz` (memory experiment) |
| Step 4 citation checker | `agent/cite_check.py` |
| Step 4 automatic test | `.github/workflows/regression.yml` (mock, every push), `results/accepted_smoke.json` (real scores 96.83 / 95.67) |
| Step 4 dashboard | `report/dashboard.html`, screenshot `report/dashboard_overview.png` (+ `_components.png`, test: `report/dashboard_test*.png`) |
| Step 4 labelled mistakes | `ERRORS.csv` (60 rows) |
| Step 5 results | `results/` (4 versions × 3 seeds on dev and on the secret test; memory experiment under `G07X_*`), `report/summary_dev.txt`, `report/table_2x2.tex` |
| Step 6 report | `report/section.tex`, `report/section.pdf` |
| Deviations | `DEVIATIONS.md` |

Rebuild every number: `bash scripts/finalize.sh` (pulls finished runs from the private HF dataset
`AwwabAamir/qanoonarena-G07-runs`). Runs were scheduled with `scripts/kaggle_main.py` /
`scripts/jobs.py`, each job one unchanged `python -m harness.evaluate` call.
