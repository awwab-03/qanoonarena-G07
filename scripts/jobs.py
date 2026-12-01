"""Run many `harness.evaluate` jobs on the GPUs of one machine (Kaggle 2xT4 / Colab T4).

Every job is ONE call of the unchanged evaluator (one version, one seed, one split), so the
results files are exactly what `python -m harness.evaluate` writes. This script only
schedules them:

  * N worker slots per GPU (several 4-bit 4B models fit on a 16 GB T4 and batch-1
    generation leaves the GPU mostly idle, so 2 processes per GPU roughly double throughput);
  * A1 jobs wait until the adapter is complete (training_info.json is written last), and are
    skipped if logs/train.failed exists;
  * several schedulers on one machine share the job list safely (a lock file per job);
  * finished jobs (results .json in results/ or in --sync) are skipped on restart, and every
    finished job is copied to --sync (Google Drive or /kaggle/working) at once;
  * --stop-starting-after H: no new job after H hours (Kaggle sessions end at 12 h).

Job syntax:  MEM:AD:SPLIT:SEED[:GROUP[:KEY=VALUE,...]]
    M3:A1:dev:13                      normal run of group --group
    M3:A1:dev:13:G07X:QA_M3_LINK=0    memory experiment, kept apart under group G07X

    python scripts/jobs.py --gpus 0 --per-gpu 2 --adapter-path adapters/a1 \
        --jobs M0:A0:dev:13 M3:A0:dev:13 M3:A1:test:42 --sync /content/drive/MyDrive/g07
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEST_FILE = "secret_test_questions.jsonl"


@dataclass(eq=True, frozen=True)
class Job:
    mem: str
    ad: str
    split: str
    seed: int
    group: str
    env: tuple = field(default=())

    @property
    def stem(self) -> str:
        return f"{self.group}_{self.mem}+{self.ad}_{self.split}_s{self.seed}"


def parse(spec: str, group: str) -> Job:
    p = spec.split(":")
    env = tuple(tuple(kv.split("=", 1)) for kv in p[5].split(",")) if len(p) > 5 and p[5] else ()
    return Job(p[0].upper(), p[1].upper(), p[2], int(p[3]), p[4] if len(p) > 4 and p[4] else group, env)


def cmd_for(job: Job, adapter_path: str) -> list[str]:
    c = [sys.executable, "-m", "harness.evaluate", "--group", job.group, "--memory", job.mem,
         "--adapter", job.ad, "--split", job.split, "--seed", str(job.seed),
         "--backend", os.environ.get("QA_BACKEND", "hf")]
    if job.split == "test":
        c += ["--questions", TEST_FILE]
    if job.ad != "A0":
        c += ["--adapter-path", adapter_path]
    return c


def is_done(job: Job, sync_dir: str) -> bool:
    if (ROOT / "results" / f"{job.stem}.json").exists():
        return True
    return bool(sync_dir) and (Path(sync_dir) / "results" / f"{job.stem}.json").exists()


def sync(sync_dir: str, job: Job) -> None:
    if os.environ.get("G07_HF_SYNC") == "1":   # also keep a copy on Hugging Face (survives restarts)
        sys.path.insert(0, str(ROOT / "scripts"))
        import hfsync
        files = list((ROOT / "results").glob(job.stem + ".*")) + list((ROOT / "traces").glob(job.stem + "_*.jsonl"))
        files += [ROOT / "logs" / f"{job.stem}.log"]
        hfsync.push(files, f"finished {job.stem}")
    if not sync_dir:
        return
    dst = Path(sync_dir)
    for sub in ("results", "traces", "logs"):
        (dst / sub).mkdir(parents=True, exist_ok=True)
    for f in (ROOT / "results").glob(job.stem + ".*"):
        shutil.copy2(f, dst / "results" / f.name)
    for f in (ROOT / "traces").glob(job.stem + "_*.jsonl"):
        shutil.copy2(f, dst / "traces" / f.name)
    lf = ROOT / "logs" / f"{job.stem}.log"
    if lf.exists():
        shutil.copy2(lf, dst / "logs" / lf.name)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--group", default="G07")
    ap.add_argument("--gpus", default="0", help="comma list, e.g. 0,1")
    ap.add_argument("--per-gpu", type=int, default=2)
    ap.add_argument("--adapter-path", default="adapters/a1")
    ap.add_argument("--jobs", nargs="+", required=True)
    ap.add_argument("--sync", default="")
    ap.add_argument("--stop-starting-after", type=float, default=0, help="hours")
    a = ap.parse_args()

    (ROOT / "logs").mkdir(exist_ok=True)
    todo = []
    for spec in a.jobs:
        j = parse(spec, a.group)
        if is_done(j, a.sync):
            log(f"skip (already done): {j.stem}")
        else:
            todo.append(j)
    slots = [g for g in a.gpus.split(",") for _ in range(a.per_gpu)]
    running: dict[int, tuple] = {}
    retries: dict = {}
    t_all = time.time()
    while todo or running:
        for slot, (p, job, t0, lf) in list(running.items()):
            if p.poll() is not None:
                lf.close()
                ok = p.returncode == 0
                log(f"{'DONE' if ok else 'FAILED'} {job.stem} in {(time.time() - t0) / 60:.1f} min (rc={p.returncode})")
                del running[slot]
                if ok:
                    sync(a.sync, job)
                elif retries.get(job, 0) < 2:   # e.g. CUDA out of memory: try again later
                    retries[job] = retries.get(job, 0) + 1
                    (ROOT / "logs" / f"{job.stem}.lock").unlink(missing_ok=True)
                    todo.append(job)
                    log(f"requeued {job.stem} (retry {retries[job]})")
                else:
                    sync(a.sync, job)
        if (ROOT / "logs" / "train.failed").exists():
            for j in [j for j in todo if j.ad != "A0"]:
                log(f"drop (training failed): {j.stem}")
            todo = [j for j in todo if j.ad == "A0"]
        if a.stop_starting_after and time.time() - t_all > a.stop_starting_after * 3600:
            for j in todo:
                log(f"not started (time limit): {j.stem}")
            todo = []
        ad_ok = (Path(a.adapter_path) / "training_info.json").exists()
        for slot, gpu in enumerate(slots):
            if slot in running:
                continue
            job = None
            for j in [j for j in todo if j.ad == "A0" or ad_ok]:
                todo.remove(j)
                if is_done(j, a.sync):
                    continue
                try:   # claim the job; another scheduler on this machine may already have it
                    os.close(os.open(ROOT / "logs" / f"{j.stem}.lock", os.O_CREAT | os.O_EXCL))
                except FileExistsError:
                    continue
                job = j
                break
            if job is None:
                continue
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu, PYTHONWARNINGS="ignore",
                       PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True", **dict(job.env))
            lf = open(ROOT / "logs" / f"{job.stem}.log", "w")
            p = subprocess.Popen(cmd_for(job, a.adapter_path), cwd=ROOT, env=env, stdout=lf, stderr=subprocess.STDOUT)
            running[slot] = (p, job, time.time(), lf)
            log(f"START {job.stem} on GPU {gpu}" + (f" env={dict(job.env)}" if job.env else ""))
        time.sleep(10)
    log(f"scheduler finished in {(time.time() - t_all) / 3600:.2f} h")


if __name__ == "__main__":
    main()
