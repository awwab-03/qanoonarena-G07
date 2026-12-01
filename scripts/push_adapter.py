"""Upload the trained adapter folder to a private Hugging Face repo (needs HF_TOKEN).

    python scripts/push_adapter.py adapters/a1 qanoonarena-G07-A1
"""
import os
import sys

from huggingface_hub import HfApi

folder = sys.argv[1] if len(sys.argv) > 1 else "adapters/a1"
name = sys.argv[2] if len(sys.argv) > 2 else "qanoonarena-G07-A1"
api = HfApi(token=os.environ["HF_TOKEN"])
user = api.whoami()["name"]
repo = f"{user}/{name}"
api.create_repo(repo, private=True, exist_ok=True)
api.upload_folder(folder_path=folder, repo_id=repo, commit_message="G07 A1 QLoRA SFT adapter")
print("adapter uploaded: https://huggingface.co/" + repo)
