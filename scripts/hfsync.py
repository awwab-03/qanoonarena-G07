"""Keep finished runs safe across Kaggle/Colab restarts: a private Hugging Face dataset repo.

    push(paths)  upload files (results, traces, logs) as soon as a job finishes
    pull()       download everything already finished, so restarted schedulers skip it

Needs HF_TOKEN. Repo: <hf user>/qanoonarena-G07-runs (private).
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
NAME = "qanoonarena-G07-runs"


def _api():
    from huggingface_hub import HfApi
    tok = os.environ.get("HF_TOKEN")
    if not tok:
        return None, None
    api = HfApi(token=tok)
    repo = f"{api.whoami()['name']}/{NAME}"
    api.create_repo(repo, repo_type="dataset", private=True, exist_ok=True)
    return api, repo


def push(paths: list[str | Path], msg: str = "sync") -> None:
    try:
        api, repo = _api()
        if not api:
            return
        from huggingface_hub import CommitOperationAdd
        ops = [CommitOperationAdd(path_in_repo=str(Path(p).resolve().relative_to(ROOT)), path_or_fileobj=str(p))
               for p in paths if Path(p).exists()]
        if ops:
            api.create_commit(repo, operations=ops, repo_type="dataset", commit_message=msg)
    except Exception as e:  # syncing must never stop a run
        print(f"[hfsync] push failed: {e}", flush=True)


def pull(dest: Path = ROOT) -> int:
    try:
        api, repo = _api()
        if not api:
            return 0
        from huggingface_hub import snapshot_download
        snapshot_download(repo, repo_type="dataset", local_dir=str(dest), token=os.environ["HF_TOKEN"],
                          allow_patterns=["results/*", "traces/*"])
        return len(list((dest / "results").glob("*.json")))
    except Exception as e:
        print(f"[hfsync] pull failed: {e}", flush=True)
        return 0


if __name__ == "__main__":
    if sys.argv[1:] == ["pull"]:
        print("pulled", pull(), "finished runs")
