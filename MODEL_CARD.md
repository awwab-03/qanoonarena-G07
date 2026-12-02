# MODEL_CARD.md — Group G07, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face) | https://huggingface.co/AwwabAamir/qanoonarena-G07-A1 (private: shared with the instructor on request; also in the Kaggle output `g07/adapter_a1/`) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q,k,v,o,gate,up,down projections) |
| Adapter hash (from the run manifest `adapter_hash`) | `a17e86fd11d7` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (1,851 gold turns, all five types; prompts in the bot's exact M0 format) |
| Length step | examples longer than `max_seq_len` = 2048 Qwen tokens: lowest-ranked retrieved documents removed (never one the gold answer cites); still too long → dropped. Result: 1,611 fitted as built, 175 trimmed, 65 dropped |
| Number of SFT examples | 1,786 (of 1,851 gold turns), 448 optimiser steps (2 epochs × 1,786 / effective batch 8) |
| Leakage check passed | `OK: no overlap with evaluation questions.` (`python -m harness.leakage_check data_sft.jsonl`) |
| Loss | completion-only (only the JSON answer is trained, not the long prompt) |

Repeat it: `python -m harness.build_sft_data --out data_sft.jsonl && python -m harness.leakage_check data_sft.jsonl && python scripts/train_sft.py --data data_sft.jsonl --out adapters/a1` (or run `notebooks/kaggle_runner.ipynb`).

## Settings (must match harness/config.yaml)
| Setting | Value |
| --- | --- |
| Epochs | 2 |
| LoRA r / alpha / dropout | 16 / 32 / 0.05 |
| Learning rate (SFT) | 2e-4, cosine schedule, 3 % warm-up |
| Batch | 1 × gradient accumulation 8 (effective 8) |
| Max sequence length | 2048 |
| Precision | fp16 mixed precision, 4-bit NF4 double-quantised base, LoRA weights kept in float32 (fp16 gradient scaling cannot unscale the bfloat16 weights the base config would give them), non-reentrant gradient checkpointing |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle NVIDIA Tesla T4 16 GB (one of 2×T4) |
| Training time (wall clock) | 322 min (5 h 22 min) |
| GPU-hours | 5.37 (one T4; the other T4 of the same session ran evaluations at the same time, which shared the 4 CPU cores and slowed both) |

## Training curves
![SFT training loss](report/sft_loss.png)

Training loss (completion tokens only): 1.26 at step 10, 0.29 at step 30, about 0.10–0.14 over the last 50 steps (full history in `report/training_info.json`).

## Results on the practice set (mean of 3 seeds)
| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | 62.36 [55.08, 69.36] | 0.65 | 0.52 |
| M0+A1 | 60.92 [55.44, 66.31] | 0.55 | 0.50 |
| M3+A0 | 95.95 [93.18, 98.17] | 0.92 | 0.94 |
| M3+A1 | 93.66 [89.81, 96.78] | 0.89 | 0.95 |

Training effect (harness.summarize, paired bootstrap): −1.81 points, 95 % CI [−5.55, +1.85].
What changed: abstain F1 0.62 → 1.00 (the adapter learned when to say "I am not sure"), but
accuracy on memory turns fell (memory recall 0.32 → 0.12 without memory), because the SFT prompts
(M0 format) often lack the section a T3/T4 answer names, so the adapter learned to name sections
from its weights.

## Known failure cases
From `ERRORS.csv` and the traces (practice set):

1. **E5/E3 — DEV-T3-0051, M3+A1 seed 13.** Gold PPC-65 is in memory, but the model answers "Section 161 of the Pakistan Penal Code (Punishment for abetting mutiny) applies"; the ungrounded citation is dropped by the citation monitor, the answer stays wrong.
2. **E4/E5 — DEV-T4-0074, M3+A1 seed 13.** Asked about CPC-96 (keyword 2023), the model answers about "section 139 of the Pakistan Penal Code" with the 1972 Law Reforms note: a memorised training answer overrides memory.
3. **E3 — DEV-T3-0042, M0+A1 seed 13.** Needs the topic from turn 1 (gold PPC-338E); without memory the adapter answers confidently with no citation instead of abstaining.
4. **E2 — DEV-T4-0077, M0+A1 seed 2026.** Wrong amendment year (expected 1929).
