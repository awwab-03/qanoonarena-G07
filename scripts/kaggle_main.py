"""Kaggle 2xT4 main run with live progress in the notebook log.

GPU 1: QLoRA SFT -> save + upload adapter -> evaluation jobs.
GPU 0: A0 evaluation jobs, then A1 jobs once the adapter exists.
Every 2 minutes it prints the scheduler events, the training progress and how far each
running evaluation is, so progress can be followed in Kaggle's "Logs" while it runs.

    python scripts/kaggle_main.py
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
OUT = Path(os.environ.get("G07_OUT", "/kaggle/working/g07"))
A0 = ("M0:A0:dev:13 M3:A0:dev:13 M0:A0:test:13 M3:A0:test:13 "
      "M0:A0:dev:42 M3:A0:dev:42 M0:A0:dev:2026 M3:A0:dev:2026").split()
A1 = ("M3:A1:test:13 M0:A1:test:13 M3:A1:dev:13 M0:A1:dev:13 M3:A1:dev:13:G07X:QA_M3_LINK=0 "
      "M3:A1:dev:42 M0:A1:dev:42 M3:A1:dev:2026 M0:A1:dev:2026 "
      "M3:A1:test:42 M0:A1:test:42 M3:A1:test:2026 M0:A1:test:2026 M3:A1:smoke:13 M3:A0:smoke:13").split()
LOGS = ROOT / "logs"
T0 = time.time()


def say(msg):
    print(f"[{time.strftime('%H:%M:%S')} +{(time.time() - T0) / 60:5.1f}m] {msg}", flush=True)


def sched(gpu: str, jobs: list[str], stop_after: float, log: str):
    with open(LOGS / log, "w") as f:
        return subprocess.call([sys.executable, "scripts/jobs.py", "--gpus", gpu, "--per-gpu", "2",
                                "--jobs", *jobs, "--sync", str(OUT), "--stop-starting-after", str(stop_after)],
                               stdout=f, stderr=subprocess.STDOUT)


def gpu1_chain():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONWARNINGS="ignore")
    with open(LOGS / "train.log", "w") as f:
        rc = subprocess.call([sys.executable, "scripts/train_sft.py", "--data", "data_sft.jsonl",
                              "--out", "adapters/a1"], stdout=f, stderr=subprocess.STDOUT, env=env)
    shutil.copy2(LOGS / "train.log", OUT / "train.log")
    if rc != 0 or not (ROOT / "adapters/a1/training_info.json").exists():
        (LOGS / "train.failed").touch()
        say(f"TRAINING FAILED (rc={rc}) - see train.log; A1 jobs dropped")
        return
    shutil.copytree("adapters/a1", OUT / "adapter_a1", dirs_exist_ok=True)
    say("training finished, adapter saved to output; uploading to Hugging Face")
    with open(LOGS / "push.log", "w") as f:
        subprocess.call([sys.executable, "scripts/push_adapter.py", "adapters/a1"], stdout=f, stderr=subprocess.STDOUT)
    say("push: " + (LOGS / "push.log").read_text().strip()[-300:])
    sched("1", A1 + A0, 5.5, "sched_gpu1.log")


def tail_progress(path: Path) -> str:
    try:
        txt = path.read_text(errors="ignore")
    except OSError:
        return ""
    parts = re.split(r"[\r\n]+", txt.strip())
    return parts[-1][-160:] if parts else ""


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    for f in ("leakage_check.txt",):
        if Path(f).exists():
            shutil.copy2(f, OUT / f)
    t1 = threading.Thread(target=gpu1_chain, daemon=True)
    t1.start()
    t0 = threading.Thread(target=sched, args=("0", A0 + A1, 8.5, "sched_gpu0.log"), daemon=True)
    t0.start()
    say("started: GPU1 training chain, GPU0 scheduler")
    seen = {}
    last_status = 0.0
    while t0.is_alive() or t1.is_alive():
        time.sleep(30)
        for name in ("sched_gpu0.log", "sched_gpu1.log"):
            p = LOGS / name
            if p.exists():
                lines = p.read_text(errors="ignore").splitlines()
                for ln in lines[seen.get(name, 0):]:
                    say(f"{name[6:10]} | {ln}")
                seen[name] = len(lines)
        if time.time() - last_status > 240:
            last_status = time.time()
            if t1.is_alive() and not (ROOT / "adapters/a1/training_info.json").exists():
                tr = tail_progress(LOGS / "train.log")
                say(f"train | {tr}")
            for lf in sorted(LOGS.glob("*.log")):
                if (LOGS / (lf.stem + ".lock")).exists() and not (ROOT / "results" / (lf.stem + ".json")).exists():
                    say(f"running | {lf.stem}: {tail_progress(lf)}")
            n = len(list((OUT / "results").glob("*.json"))) if (OUT / "results").exists() else 0
            say(f"finished runs saved to output: {n}")
    for p in LOGS.glob("*.log"):
        (OUT / "logs").mkdir(exist_ok=True)
        shutil.copy2(p, OUT / "logs" / p.name)
    shutil.make_archive("/kaggle/working/g07_out", "zip", OUT)
    say("ALL DONE - download /kaggle/working/g07_out.zip from the Output tab")


if __name__ == "__main__":
    main()
