"""Check that a Toy Blocks dataset can be trained on, before handing it to the team. General environment.

    python scripts/toy_blocks/check_trainable.py toyblocks-v1                      # loader checks (1-2 min)
    python scripts/toy_blocks/check_trainable.py toyblocks-v1 --train-steps 50     # plus a short lerobot-train run
    python scripts/toy_blocks/check_trainable.py toyblocks-v1 --train-steps 50 --policy diffusion

Loader checks (LeRobotDataset, the class lerobot-train uses):
  * the features the policy sees are exactly observation.state (9 joints) and the front and wrist
    cameras (480 x 640) that scripts/rollout.py feeds the policy, and the output is "action";
    the verification columns (object_position.*, lighting.*, object_color.*) are not policy inputs;
  * normalization statistics exist for action, state and both cameras;
  * samples from the first, a middle and the last episode decode with a 16-step action chunk and a
    2-step observation history (Diffusion Policy's defaults): right shapes, no NaN, images not blank,
    a non-empty task text;
  * episode lengths are plausible (no empty or cut-off episodes).
--train-steps N then runs lerobot-train for N steps on the local folder (no W&B, no upload, no
checkpoint): if that finishes, the training teammate's command works on this dataset.
Exit status 0 when every check passes.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
EXPECTED_STATE_DIM = 9  # 7 arm joints + 2 finger joints (docs/lerobot_training.md, FEATURES)
EXPECTED_CAMERAS = {"observation.images.front": (480, 640, 3), "observation.images.wrist": (480, 640, 3)}
EXPECTED_FPS = 60
MIN_EPISODE_SECONDS = 10.0  # a complete three-block episode takes far longer; shorter ones are cut off


class Checks:
    def __init__(self) -> None:
        self.failed = 0

    def ok(self, message: str) -> None:
        print(f"  OK    {message}")

    def fail(self, message: str) -> None:
        self.failed += 1
        print(f"  FAIL  {message}")

    def check(self, condition: bool, message: str, detail: str = "") -> bool:
        if condition:
            self.ok(message)
        else:
            self.fail(f"{message}{': ' + detail if detail else ''}")
        return condition


def resolve_dataset(target: str) -> Path:
    path = Path(target)
    if path.is_dir():
        return path.resolve()
    user = os.environ.get("HF_USER")
    if not user:
        raise SystemExit(f"'{target}' is not a folder and HF_USER is not set (export HF_USER=<your-huggingface-username>)")
    path = ROOT / "datasets" / user / target
    if not path.is_dir():
        raise SystemExit(f"No dataset at {path}")
    return path


def loader_checks(root: Path, repo_id: str, checks: Checks) -> None:
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.datasets.utils import dataset_to_policy_features

    print("Metadata")
    meta = LeRobotDatasetMetadata(repo_id, root=root)
    features = meta.features
    checks.check(meta.fps == EXPECTED_FPS, f"fps {meta.fps}", f"expected {EXPECTED_FPS} (one frame per control step)")
    checks.check(meta.total_episodes > 0, f"{meta.total_episodes} episodes, {meta.total_frames} frames")

    policy_features = dataset_to_policy_features(features)
    inputs = sorted(k for k in policy_features if k != "action")
    expected_inputs = sorted(["observation.state", *EXPECTED_CAMERAS])
    checks.check(inputs == expected_inputs, f"policy inputs {inputs}", f"expected {expected_inputs}")
    checks.check("action" in policy_features, "policy output 'action'")
    state_shape = tuple(features.get("observation.state", {}).get("shape", ()))
    checks.check(state_shape == (EXPECTED_STATE_DIM,), f"observation.state shape {state_shape}", f"expected ({EXPECTED_STATE_DIM},)")
    action_shape = tuple(features.get("action", {}).get("shape", ()))
    checks.check(len(action_shape) == 1 and action_shape[0] > 0, f"action shape {action_shape}")
    for key, shape in EXPECTED_CAMERAS.items():
        got = tuple(features.get(key, {}).get("shape", ()))
        checks.check(got == shape and features.get(key, {}).get("dtype") == "video", f"{key} video {got}", f"expected {shape}")

    stats = meta.stats or {}
    missing = [k for k in ["action", "observation.state", *EXPECTED_CAMERAS] if k not in stats]
    checks.check(not missing, "normalization statistics for action, state and cameras", f"missing {missing}")

    lengths = [int(meta.episodes[i]["length"]) for i in range(meta.total_episodes)]
    short = [i for i, n in enumerate(lengths) if n < MIN_EPISODE_SECONDS * meta.fps]
    checks.check(
        not short,
        f"episode lengths {min(lengths) / meta.fps:.1f}-{max(lengths) / meta.fps:.1f} s",
        f"{len(short)} episode(s) shorter than {MIN_EPISODE_SECONDS:.0f} s: {short[:10]}",
    )

    print("Samples (video decoding, Diffusion-style history and action chunk)")
    dt = 1.0 / meta.fps
    delta = {"observation.state": [-dt, 0.0], "action": [i * dt for i in range(-1, 15)]}
    delta.update({key: [-dt, 0.0] for key in EXPECTED_CAMERAS})
    dataset = LeRobotDataset(repo_id, root=root, delta_timestamps=delta)
    last = meta.total_episodes - 1
    picks = []
    for episode in sorted({0, last // 2, last}):
        start, end = int(meta.episodes[episode]["dataset_from_index"]), int(meta.episodes[episode]["dataset_to_index"])
        picks += [(episode, start), (episode, (start + end) // 2), (episode, end - 1)]
    started = time.time()
    for episode, index in picks:
        item = dataset[index]
        where = f"episode {episode}, frame {index - int(meta.episodes[episode]['dataset_from_index'])}"
        problems = []
        if tuple(item["action"].shape) != (16, *action_shape):
            problems.append(f"action {tuple(item['action'].shape)}")
        if tuple(item["observation.state"].shape) != (2, EXPECTED_STATE_DIM):
            problems.append(f"state {tuple(item['observation.state'].shape)}")
        for key, (h, w, c) in EXPECTED_CAMERAS.items():
            image = item[key]
            if tuple(image.shape) != (2, c, h, w):
                problems.append(f"{key} {tuple(image.shape)}")
            elif float(image.std()) < 0.01:
                problems.append(f"{key} is blank (std {float(image.std()):.4f})")
        for key in ("action", "observation.state"):
            if not torch.isfinite(item[key]).all():
                problems.append(f"{key} has NaN/inf")
        if not str(item.get("task", "")).strip():
            problems.append("empty task text")
        checks.check(not problems, f"{where}: shapes, values, task '{str(item.get('task', ''))[:50]}'", "; ".join(problems))
    print(f"  ({len(picks)} samples decoded in {time.time() - started:.1f} s)")


def train_smoke(root: Path, repo_id: str, steps: int, policy: str, checks: Checks) -> None:
    out = ROOT / "outputs" / "train_smoke" / f"{root.name}_{policy}_{time.strftime('%Y%m%d_%H%M%S')}"
    command = [
        "lerobot-train",
        f"--dataset.repo_id={repo_id}",
        f"--dataset.root={root}",
        f"--policy.type={policy}",
        "--policy.device=cuda",
        "--policy.push_to_hub=false",
        f"--steps={steps}",
        "--batch_size=2",
        "--num_workers=2",
        "--log_freq=10",
        "--save_checkpoint=false",
        "--wandb.enable=false",
        f"--output_dir={out}",
        f"--job_name=smoke_{root.name}",
    ]
    print(f"Training smoke test ({steps} steps of {policy})\n  " + " ".join(command))
    started = time.time()
    result = subprocess.run(command)
    checks.check(result.returncode == 0, f"lerobot-train finished in {time.time() - started:.0f} s", f"exit status {result.returncode}; see the output above")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("dataset", help="Dataset name under datasets/${HF_USER}/, or a dataset folder.")
    parser.add_argument("--repo-id", help="Repo id (default: <folder's parent>/<folder>).")
    parser.add_argument("--train-steps", type=int, default=0, help="Also run lerobot-train for this many steps (e.g. 50).")
    parser.add_argument("--policy", default="act", help="Policy type of the training smoke test (default act; e.g. diffusion).")
    args = parser.parse_args(argv)

    root = resolve_dataset(args.dataset)
    repo_id = args.repo_id or f"{root.parent.name}/{root.name}"
    print(f"Dataset {repo_id} at {root}")
    checks = Checks()
    try:
        loader_checks(root, repo_id, checks)
    except Exception as exc:  # a dataset LeRobot cannot open fails here
        checks.fail(f"LeRobot could not load the dataset: {type(exc).__name__}: {exc}")
    if args.train_steps > 0 and not checks.failed:
        train_smoke(root, repo_id, args.train_steps, args.policy, checks)
    print()
    if checks.failed:
        print(f"{checks.failed} check(s) FAILED: do not hand this dataset to the team yet.")
        return 1
    print("All checks passed: the dataset loads like lerobot-train loads it" + (" and a short training run works." if args.train_steps else "."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
