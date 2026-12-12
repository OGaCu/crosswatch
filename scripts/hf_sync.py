"""Share trained results and feature caches with teammates through a private Hugging Face repo.

    uv run hf auth login                                         # once, with a write token
    uv run scripts/hf_sync.py push --repo <user-or-org>/crosswatch-artifacts            # runs/ + small caches
    uv run scripts/hf_sync.py push --repo ... --what runs,cache,dinov2                  # + DINOv2 embeddings (~0.5 GB)
    uv run scripts/hf_sync.py pull --repo ... --what runs,cache,dinov2                  # teammate: skip recomputing

What goes where (paths in the repo mirror the project, so `pull` drops files back in place):
    runs     runs/**  (checkpoints, test/val predictions, metrics.json, logs, results tables, demo videos)
    cache    data/cache/samples_*.npz, data/cache/depth_*.npz            (sample index + depth features, ~2 MB)
    dinov2   data/cache/dinov2_vits14/**                                  (embeddings; needed to retrain visual models)
    crops    data/cache/crops112/**                                       (~3 GB; only for retraining PCPA)
    pose     data/cache/pose_<model>/*.npz                                (YOLOv8 keypoints, ~13 MB; `pose` input group)
    figures  figures/**

The repo is created PRIVATE. Add teammates on the Hub (or create it under an HF organisation you share).
Licences: PIE annotations are MIT; depth features come from DJPAUL25/pie-pedestrian-depth (research-only) - keep the
repo private or check the licences before making it public. Raw PIE videos are never uploaded.
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crosswatch import config as C  # noqa: E402

GROUPS = {
    "runs": ["runs/**"],
    "cache": ["data/cache/samples_*.npz", "data/cache/depth_*.npz"],
    "dinov2": ["data/cache/dinov2_vits14/**"],
    "crops": ["data/cache/crops112/**"],
    "pose": ["data/cache/pose_*/*.npz"],                                  # YOLOv8 keypoints (~13 MB), no videos needed
    "figures": ["figures/**"],
}
IGNORE = ["**/*.raw.mp4", "**/.DS_Store", "**/__pycache__/**"]

CARD = """---
license: other
license_name: research-only
tags: [pedestrian-crossing-prediction, pie, pedestrianactionbenchmark]
---
# CrossWatch artifacts (private)

Trained runs and feature caches for the CrossWatch project (pedestrian crossing prediction on PIE, PAB protocol).
Pull into a clone of the code repo with:

    uv run scripts/hf_sync.py pull --repo {repo} --what runs,cache,dinov2

- `runs/<name>/`: `best.pt` / `model.pt`, `test_preds.csv`, `val_preds.csv`, `metrics.json`; `runs/logs/`, results
  tables (`opt_results.md`, `opt_compare.md`, `results.md`) and demo videos.
- `data/cache/`: sample index, depth features, DINOv2 embeddings (and PCPA crops if uploaded).
- `figures/`: paper figures + captions.

Code version: git commit `{commit}` (branch `{branch}`).
Licences: PIE annotations MIT (Rasouli et al., ICCV 2019). Depth features derived from
DJPAUL25/pie-pedestrian-depth (research-only, Apple Depth Pro 2 model licence). Do not make public without checking.
"""


def git(*args):
    import subprocess
    return subprocess.run(["git", *args], cwd=C.ROOT, capture_output=True, text=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("action", choices=["push", "pull"])
    ap.add_argument("--repo", required=True, help="<user-or-org>/<name>")
    ap.add_argument("--what", default="runs,cache", help="comma list of: " + ",".join(GROUPS))
    ap.add_argument("--public", action="store_true", help="create the repo public (default private)")
    a = ap.parse_args()
    patterns = [p for g in a.what.split(",") for p in GROUPS[g]]

    from huggingface_hub import HfApi, snapshot_download
    if a.action == "pull":
        snapshot_download(a.repo, repo_type="model", local_dir=str(C.ROOT), allow_patterns=patterns)
        print(f"pulled {a.what} from {a.repo} into {C.ROOT}")
        return

    api = HfApi()
    api.create_repo(a.repo, repo_type="model", private=not a.public, exist_ok=True)
    missing = [g for g in a.what.split(",") if not any(C.ROOT.glob(GROUPS[g][0].replace("/**", "")))]
    if missing:
        sys.exit(f"nothing to upload for: {missing} (not on this machine)")
    card = CARD.format(repo=a.repo, commit=git("rev-parse", "--short", "HEAD"), branch=git("branch", "--show-current"))
    api.upload_file(path_or_fileobj=card.encode(), path_in_repo="README.md", repo_id=a.repo, repo_type="model")
    api.upload_folder(folder_path=str(C.ROOT), repo_id=a.repo, repo_type="model", allow_patterns=patterns,
                      ignore_patterns=IGNORE, commit_message=f"sync {a.what} @ {git('rev-parse', '--short', 'HEAD')}")
    print(f"pushed {a.what} to https://huggingface.co/{a.repo} ({'public' if a.public else 'private'})")


if __name__ == "__main__":
    main()
