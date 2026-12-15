"""Merge toy-blocks datasets recorded in parallel into one LeRobot v3 dataset (general env).

    python scripts/toy_blocks/merge_datasets.py <output-name> <input-name> [<input-name> ...]

Several collect.sh processes can record at the same time, each into its own dataset (--name), to use
the machine while the video encoder of one process blocks its simulation. This script joins them:
lerobot.datasets.dataset_tools.merge_datasets concatenates the parquet files and stream-copies the
videos (no re-encoding, so frames are bit-identical), then every input's collection_logs/ is copied into
the output so the attempt logs and profiles travel with the merged dataset.

Inputs are read from datasets/$HF_USER/<name>; the output is written to datasets/$HF_USER/<output-name>,
which must not exist yet. Episodes keep the order of the inputs. Run verify.sh, dataset_report.py and
check_trainable.py on the output, as for any dataset.

Parallel recording: give every process its own --name and seed, and its own placeholder HDF5 file
(generate.py opens ./datasets/dataset.hdf5 at start-up, and two processes starting together collide):

    bash scripts/toy_blocks/collect.sh --name toyblocks-v1-p1 --profile v1_mix_perturb --attempts 56 \\
        --num-envs 8 --seed 101 -- --dataset_file ./outputs/collection/toyblocks-v1-p1/recorder_placeholder.hdf5
"""

import filecmp
import os
import shutil
import sys
from pathlib import Path

from lerobot.datasets.dataset_tools import merge_datasets
from lerobot.datasets.lerobot_dataset import LeRobotDataset

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    if len(sys.argv) < 3 or sys.argv[1] in ("-h", "--help"):
        sys.exit(__doc__)
    user = os.environ.get("HF_USER") or sys.exit("HF_USER is not set")
    root = ROOT / "datasets" / user
    out_name, in_names = sys.argv[1], sys.argv[2:]
    out_dir = root / out_name
    if out_dir.exists():
        sys.exit(f"{out_dir} already exists; pick a new output name")
    for name in in_names:
        if not (root / name / "meta" / "info.json").is_file():
            sys.exit(f"{root / name} is not a dataset")

    datasets = [LeRobotDataset(f"{user}/{name}", root=root / name) for name in in_names]
    for name, ds in zip(in_names, datasets):
        print(f"  {name}: {ds.meta.total_episodes} episodes, {ds.meta.total_frames} frames")
    merged = merge_datasets(datasets, output_repo_id=f"{user}/{out_name}", output_dir=out_dir)

    logs_out = out_dir / "collection_logs"
    logs_out.mkdir(parents=True, exist_ok=True)
    for name in in_names:
        for src in sorted((root / name / "collection_logs").glob("*")):
            dst = logs_out / src.name
            if dst.exists():
                if filecmp.cmp(src, dst, shallow=False):
                    continue
                dst = logs_out / f"{name}__{src.name}"
            shutil.copy2(src, dst)

    expected = sum(ds.meta.total_episodes for ds in datasets)
    print(
        f"merged {out_dir}: {merged.meta.total_episodes} episodes (expected {expected}), "
        f"{merged.meta.total_frames} frames"
    )
    print("collection_logs:", ", ".join(sorted(p.name for p in logs_out.iterdir())))
    if merged.meta.total_episodes != expected:
        sys.exit("episode count mismatch")


if __name__ == "__main__":
    main()
