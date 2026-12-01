# MODEL_CARD.md — Group G07, training type A1 (QLoRA SFT)

## Adapter
| Item | Value |
| --- | --- |
| Download link (Hugging Face) | `TBD_HF_LINK` (also in the Kaggle output `g07/adapter_a1/`) |
| Base model | Qwen/Qwen3-4B-Instruct-2507 (from harness/config.yaml) |
| Method | QLoRA SFT (4-bit NF4 base, LoRA on q,k,v,o,gate,up,down projections) |
| Adapter hash (from the run manifest `adapter_hash`) | `TBD_HASH` |

## Training data
| Item | Value |
| --- | --- |
| Source | `python -m harness.build_sft_data --out data_sft.jsonl` on the train split (1,851 gold turns, all five types; prompts in the bot's exact M0 format) |
| Length step | examples longer than `max_seq_len` = 2048 Qwen tokens: lowest-ranked retrieved documents removed (never one the gold answer cites); still too long → dropped. Result: `TBD_LENGTH` |
| Number of SFT examples | `TBD_N` |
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
| Precision | fp16 compute, 4-bit NF4 double-quantised base, gradient checkpointing |
| Seed | 13 |

## Cost
| Item | Value |
| --- | --- |
| GPU | Kaggle NVIDIA Tesla T4 16 GB (one of 2×T4) |
| Training time (wall clock) | `TBD_MIN` min |
| GPU-hours | `TBD_GPUH` |

## Training curves
![SFT training loss](report/sft_loss.png)

## Results on the practice set (mean of 3 seeds)
| Version | Score | Accuracy | Citation F1 |
| --- | --- | --- | --- |
| M0+A0 | TBD | | |
| M0+A1 | TBD | | |

## Known failure cases
TBD after the dev runs (from ERRORS.csv).
