"""Step 3 (A1): QLoRA supervised fine-tuning of the pinned backbone - Group G07.

This is the notebook `notebooks/finetune_qlora.ipynb` (sections 1-4) as one repeatable
script, so it can run in the background on Kaggle/Colab:

    python -m harness.build_sft_data --out data_sft.jsonl
    python -m harness.leakage_check data_sft.jsonl
    python scripts/train_sft.py --data data_sft.jsonl --out adapters/a1

Every training setting comes from harness/config.yaml (epochs, LoRA r/alpha/dropout,
learning rate, max_seq_len, seed). Nothing is tuned on dev or test questions.

One extra data step (documented in MODEL_CARD.md): the harness builds prompts up to
3072 tokens, but the fixed training limit is max_seq_len = 2048. TRL cuts long examples
from the END, which would delete the target answer. So, before training, each example
that is longer than 2048 real tokens has its lowest-ranked retrieved documents removed
(never a document the gold answer cites) until it fits. Prompts that still do not fit are
dropped. The number of trimmed / dropped examples is printed and saved.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import yaml  # noqa: E402


def trim_example(msgs, tok, limit, gold_ids):
    """Remove lowest-ranked DOCUMENTS blocks (not cited by gold) until the chat fits."""
    def n_tokens(m):
        return len(tok.apply_chat_template(m, tokenize=True))

    if n_tokens(msgs) <= limit:
        return msgs, "ok"
    user = msgs[1]["content"]
    head, rest = user.split("DOCUMENTS:\n", 1)
    docs_part, tail = rest.split("\n\nMEMORY:\n", 1)
    blocks = docs_part.split("\n\n[")
    blocks = [blocks[0]] + ["[" + b for b in blocks[1:]]
    keep = list(blocks)
    for i in range(len(blocks) - 1, -1, -1):
        b = blocks[i]
        if any(f"[{g}" in b[:40] for g in gold_ids):
            continue
        keep.remove(b)
        new = [msgs[0], {"role": "user", "content": head + "DOCUMENTS:\n" + "\n\n".join(keep) + "\n\nMEMORY:\n" + tail},
               msgs[2]]
        if n_tokens(new) <= limit:
            return new, "trimmed"
    return None, "dropped"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data_sft.jsonl")
    ap.add_argument("--out", default="adapters/a1")
    ap.add_argument("--max-steps", type=int, default=-1, help="only for a quick smoke test")
    a = ap.parse_args()

    import torch
    from datasets import Dataset
    from peft import LoraConfig
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
    from trl import SFTConfig, SFTTrainer
    import inspect

    cfg = yaml.safe_load(open(ROOT / "harness/config.yaml"))
    T, BASE, SEED = cfg["training"], cfg["model"]["base_model"], cfg["seeds"][0]
    random.seed(SEED)
    torch.manual_seed(SEED)
    print("GPU:", torch.cuda.get_device_name(0), "| budget:", T, flush=True)

    tok = AutoTokenizer.from_pretrained(BASE)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    rows = [json.loads(l) for l in open(a.data)]
    rows = rows[: T["max_train_examples"]]
    data, stats = [], {"ok": 0, "trimmed": 0, "dropped": 0}
    for r in rows:
        gold = json.loads(r["messages"][-1]["content"]).get("citations", [])
        msgs, st = trim_example(r["messages"], tok, T["max_seq_len"] - 8, gold)
        stats[st] += 1
        if msgs:
            data.append({"prompt": msgs[:-1], "completion": [msgs[-1]]})
    print("length check:", stats, flush=True)
    ds = Dataset.from_list(data).shuffle(seed=SEED)

    bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                             bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
    model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map={"": 0},
                                                 torch_dtype=torch.float16)
    model.config.use_cache = False
    lora = LoraConfig(r=T["lora_r"], lora_alpha=T["lora_alpha"], lora_dropout=T["lora_dropout"],
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
                      task_type="CAUSAL_LM")

    def make_args(cls, **kw):
        names = set(getattr(cls, "__dataclass_fields__", {})) or set(inspect.signature(cls).parameters)
        if "max_length" not in names and "max_seq_length" in names and "max_length" in kw:
            kw["max_seq_length"] = kw.pop("max_length")
        dropped = [k for k in kw if k not in names]
        if dropped:
            print("note: this TRL version ignores", dropped)
        return cls(**{k: v for k, v in kw.items() if k in names})

    args = make_args(SFTConfig, output_dir="outputs/sft", num_train_epochs=T["epochs"],
                     learning_rate=T["learning_rate"], per_device_train_batch_size=1,
                     gradient_accumulation_steps=8, lr_scheduler_type="cosine", warmup_ratio=0.03,
                     logging_steps=10, save_strategy="no", fp16=True, bf16=False,
                     gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
                     max_length=T["max_seq_len"], completion_only_loss=True,
                     seed=SEED, report_to="none", max_steps=a.max_steps)
    kw = dict(model=model, args=args, train_dataset=ds, processing_class=tok, peft_config=lora)
    if "processing_class" not in inspect.signature(SFTTrainer.__init__).parameters:
        kw["tokenizer"] = kw.pop("processing_class")
    trainer = SFTTrainer(**kw)
    # The LoRA weights must be float32 for fp16 mixed precision on a T4: the base config is
    # bfloat16, and fp16 gradient scaling cannot unscale bfloat16 gradients.
    n_cast = 0
    for _, p in trainer.model.named_parameters():
        if p.requires_grad and p.dtype != torch.float32:
            p.data = p.data.float()
            n_cast += 1
    print(f"trainable tensors cast to float32: {n_cast}", flush=True)

    t0 = time.time()
    trainer.train()
    minutes = (time.time() - t0) / 60
    out = Path(a.out)
    trainer.model.save_pretrained(out)
    tok.save_pretrained(out)

    hist = [h for h in trainer.state.log_history if "loss" in h]
    info = {"gpu": torch.cuda.get_device_name(0), "train_minutes": round(minutes, 1),
            "gpu_hours": round(minutes / 60, 2), "examples": len(ds), "length_check": stats,
            "steps": trainer.state.global_step, "settings": T, "seed": SEED,
            "loss_history": [{"step": h["step"], "loss": h["loss"]} for h in hist]}
    Path("outputs").mkdir(exist_ok=True)
    (out / "training_info.json").write_text(json.dumps(info, indent=2))
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        plt.plot([h["step"] for h in hist], [h["loss"] for h in hist])
        plt.xlabel("step"); plt.ylabel("training loss"); plt.title("G07 A1 SFT training loss")
        plt.savefig(out / "sft_loss.png", dpi=150, bbox_inches="tight")
    except Exception as e:  # the plot is a nice-to-have
        print("plot failed:", e)
    print(f"SFT done in {minutes:.1f} min -> {out}", flush=True)


if __name__ == "__main__":
    main()
