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


def sched(gpu: str, jobs: list[str], stop_after: float, log: str, per_gpu: int = 2):
    with open(LOGS / log, "w") as f:
        return subprocess.call([sys.executable, "scripts/jobs.py", "--gpus", gpu, "--per-gpu", str(per_gpu),
                                "--jobs", *jobs, "--sync", str(OUT), "--stop-starting-after", str(stop_after)],
                               stdout=f, stderr=subprocess.STDOUT)


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()


def fetch_adapter() -> bool:
    """Reuse an adapter already trained and uploaded in an earlier session."""
    try:
        from huggingface_hub import HfApi, snapshot_download
        api = HfApi(token=os.environ["HF_TOKEN"])
        repo = f"{api.whoami()['name']}/qanoonarena-G07-A1"
        if "training_info.json" not in api.list_repo_files(repo):
            return False
        snapshot_download(repo, local_dir="adapters/a1", token=os.environ["HF_TOKEN"])
        say(f"adapter already trained: downloaded {repo}")
        return True
    except Exception:
        return False


def gpu1_chain():
    sys.path.insert(0, str(ROOT / "scripts"))
    import hfsync
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", PYTHONWARNINGS="ignore",
               PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    ok = fetch_adapter()
    attempt = 0
    while not ok:
        attempt += 1
        say(f"training attempt {attempt} with code {git_head()[:7]}")
        with open(LOGS / "train.log", "w") as f:
            rc = subprocess.call([sys.executable, "scripts/train_sft.py", "--data", "data_sft.jsonl",
                                  "--out", "adapters/a1"], stdout=f, stderr=subprocess.STDOUT, env=env)
        ok = rc == 0 and (ROOT / "adapters/a1/training_info.json").exists()
        hfsync.push([LOGS / "train.log"], f"train.log attempt {attempt}")
        if ok:
            break
        lines = re.split(r"[\r\n]+", (LOGS / "train.log").read_text(errors="ignore"))
        say(f"TRAINING ATTEMPT {attempt} FAILED (rc={rc}). Last lines of train.log:")
        for ln in [x for x in lines if x.strip()][-25:]:
            print("    | " + ln[:300], flush=True)
        if attempt >= 4 or time.time() - T0 > 4 * 3600:
            break
        say("waiting for a fix to be pushed to GitHub (checking every minute)...")
        head = git_head()
        while git_head() == head and time.time() - T0 < 4 * 3600:
            time.sleep(60)
            subprocess.run(["git", "pull", "-q"], capture_output=True)
        say(f"new code {git_head()[:7]} - retrying training")
    shutil.copy2(LOGS / "train.log", OUT / "train.log") if (LOGS / "train.log").exists() else None
    if not ok:
        (LOGS / "train.failed").touch()
        say("TRAINING GAVE UP - A1 jobs dropped; GPU 1 runs A0 jobs")
        sched("1", A0, 8.0, "sched_gpu1.log")
        return
    shutil.copytree("adapters/a1", OUT / "adapter_a1", dirs_exist_ok=True)
    if attempt:
        say("training finished, adapter saved to output; uploading to Hugging Face")
        with open(LOGS / "push.log", "w") as f:
            subprocess.call([sys.executable, "scripts/push_adapter.py", "adapters/a1"], stdout=f, stderr=subprocess.STDOUT)
        say("push: " + (LOGS / "push.log").read_text().strip()[-300:])
    sched("1", A1 + A0, 8.0, "sched_gpu1.log")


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
    os.environ["G07_HF_SYNC"] = "1"
    sys.path.insert(0, str(ROOT / "scripts"))
    import hfsync
    say(f"runs already finished in earlier sessions (from Hugging Face): {hfsync.pull()}")
    for f in ("leakage_check.txt",):
        if Path(f).exists():
            shutil.copy2(f, OUT / f)
    ovr = ROOT / "control" / "session_jobs.txt"
    if ovr.exists():   # follow-up / parallel session: run only the listed jobs, never train
        jobs = ovr.read_text().split()
        hours = float(os.environ.get("G07_HOURS", "9.5"))
        say(f"job-list mode ({len(jobs)} jobs from control/session_jobs.txt), no training")

        def adapter_poll():
            while not (ROOT / "adapters/a1/training_info.json").exists():
                if fetch_adapter():
                    shutil.copytree("adapters/a1", OUT / "adapter_a1", dirs_exist_ok=True)
                    break
                time.sleep(300)
        threading.Thread(target=adapter_poll, daemon=True).start()
        t0 = threading.Thread(target=sched, args=("0", jobs, hours, "sched_gpu0.log", 2), daemon=True)
        t1 = threading.Thread(target=sched, args=("1", jobs, hours, "sched_gpu1.log", 2), daemon=True)
        t0.start(); time.sleep(5); t1.start()
    else:
        t1 = threading.Thread(target=gpu1_chain, daemon=True)
        t1.start()
        t0 = threading.Thread(target=sched, args=("0", A0 + A1, 9.0, "sched_gpu0.log", 2), daemon=True)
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
