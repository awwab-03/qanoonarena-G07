# DEVIATIONS.md — Group G07

No change was made to `harness/` or to `harness/config.yaml` (the CI check "Harness is
unchanged" compares with the first commit, which is the untouched starter kit). The items
below are not changes to the fixed rules, but we list them so the results can be checked.

| Date | What we changed / did | Why | Which results it affects |
| --- | --- | --- | --- |
| 2026-12-02 | `agent/__init__.py`: added `from __future__ import annotations` | lets the agent import on Python 3.9 (our laptop) for mock tests; no effect on behaviour | none |
| 2026-12-02 | Real-model runs used `pip install "transformers>=4.51,<5"` | transformers 5 changes the return type of `apply_chat_template`, which the fixed `HFBackend` relies on; `<5` keeps the backend working as written. Still satisfies `requirements.txt` (`>=4.51`). | all hf runs |
| 2026-12-02 | Runs were scheduled by `scripts/jobs.py`, which calls the unchanged `python -m harness.evaluate` once per version × seed × split, with 2 processes per GPU (Kaggle 2×T4, Colab T4) | the free GPUs could not finish 24 runs × 931/241 turns in time one run after another | latency numbers (latency_ms) are measured with 2 processes sharing one GPU, so they are higher than a single-process run; scores and tokens are unaffected |
| 2026-12-02 | SFT data: examples longer than `max_seq_len = 2048` tokens had their lowest-ranked retrieved documents removed (never a gold-cited one) before training; examples that still did not fit were dropped. Counts are in `MODEL_CARD.md`. | TRL truncates from the end, which would cut off the target answer; the 2048 limit itself was kept | A1 adapter |
| 2026-12-02 | Real-model smoke score accepted from the Kaggle smoke run (`results/G07_M3+A1_smoke_s13.json`) instead of running `harness.smoke` on the laptop (no NVIDIA GPU). GitHub CI uses the mock backend as designed. | no local GPU | `results/accepted_smoke.json` |
| 2026-12-02 | Memory experiment (Step 5.2) results are stored under group id `G07X` (`results/G07X_*`) | so they do not overwrite or mix with the four main versions in `harness.summarize --group G07` | memory experiment only |
