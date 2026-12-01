"""Push the converted Square LeRobotDataset to its private Hub repo (roadmap step 7, D10, #16).

Revisions:
- ``main``: the full dataset (200 episodes) with LeRobot's dataset-wide ``meta/stats.json``;
  tagged by LeRobot with its codebase version (``v3.0``).
- ``train``: a branch from that commit whose only change is ``meta/stats.json``, replaced by
  ``stats_train.json`` (aggregated from the 180 ``train`` episodes). Train with
  ``--dataset.revision=train --dataset.episodes=<train list>``; LeRobot 0.7.0 would otherwise
  normalize with stats that include the validation episodes.

Prints the commit SHA of both revisions for the manifest. Large transfer: run on a CLAIX copy
node, not a login node (docs/COMPUTE.md), inside the LeRobot container with HF_HOME pointing to
the stored token, e.g.
    apptainer exec --cleanenv --env HF_HOME=$HOME/.cache/huggingface,PYTHONPATH=/workspace/src \\
        --pwd /workspace --bind "$PWD:/workspace,$HPCWORK/franka-il:/data" $SIF \\
        python jobs/push_lerobot_hub.py --repo-id USER/square-ph-image84 \\
            --root /data/data/square_image84/lerobot --train-stats /data/data/square_image84/stats_train.json
"""

import argparse
from pathlib import Path

from huggingface_hub import HfApi


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo-id", required=True)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--train-stats", type=Path, required=True)
    ap.add_argument("--license", default="mit", help="source robomimic_datasets is MIT")
    args = ap.parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    api = HfApi()
    ds = LeRobotDataset(args.repo_id, root=args.root)
    assert ds.meta.total_episodes == 200 and ds.meta.total_frames == 30154, "not the full dataset"
    ds.push_to_hub(private=True, license=args.license, tag_version=True)
    main_sha = api.list_repo_refs(args.repo_id, repo_type="dataset").branches
    main_sha = next(b.target_commit for b in main_sha if b.name == "main")

    api.create_branch(args.repo_id, repo_type="dataset", branch="train", revision=main_sha, exist_ok=False)
    commit = api.upload_file(
        path_or_fileobj=str(args.train_stats),
        path_in_repo="meta/stats.json",
        repo_id=args.repo_id,
        repo_type="dataset",
        revision="train",
        commit_message="stats from the 180 robomimic `train` episodes (LeRobot 0.7.0 uses meta/stats.json for any episode subset)",
    )
    print(f"main  {main_sha}")
    print(f"train {commit.oid}")


if __name__ == "__main__":
    main()
