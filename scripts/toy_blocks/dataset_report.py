"""Report on a recorded Toy Blocks Collection dataset, and a profile that fills its gaps. General environment.

    python scripts/toy_blocks/dataset_report.py toyblocks-v1            # datasets/${HF_USER}/toyblocks-v1
    python scripts/toy_blocks/dataset_report.py path/to/dataset --frames 8

Writes outputs/dataset_report/<name>/:
  report.md          the numbers below, for the team and the course report
  summary.json       the same, machine-readable
  positions.png      initial block positions with the evaluation area and the spec areas
  lighting.png       light intensity x color temperature per episode, with the spec's cells
  idle.png           share of near-stationary frames per episode
  attempts.png       start positions of all attempts, successful vs failed (needs attempt logs)
  frames.png         first and last camera frames of some episodes (--frames N)
  fill_profile.json  a collection profile that targets the cells below the specs' minimum
                     (only when some are): bash scripts/toy_blocks/collect.sh --name <name> \
                       --profile outputs/dataset_report/<name>/fill_profile.json --attempts N --seed S

It reads the dataset's parquet files (and, for --frames, its videos), the team's specs in
my_specs/toy_blocks/ (cells are counted exactly as "scripts/store.py verify" counts them) and the
attempt logs in <dataset>/collection_logs/ that scripts/toy_blocks/collect.sh copies there.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys
from collections import Counter
from decimal import Decimal
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import attempt_stats  # noqa: E402

from data_verification.axes.object_property.coverage import contains_phrase  # noqa: E402
from data_verification.dataset import (  # noqa: E402
    LIGHTING_KEY_PREFIX,
    LIGHTING_NAMES,
    DatasetError,
    read_episode_tasks,
    read_first_frame_vectors,
    read_initial_placements,
)
from data_verification.grid import lattice_index  # noqa: E402

TASK = "HCIS-ToyBlocksCollection-SingleArm-v0"
BLOCKS = ("green_block", "blue_block", "red_block")
BLOCK_LABELS = {"green_block": "green bridge", "blue_block": "blue cylinder", "red_block": "red triangle"}

# The public evaluation (eval/toy_blocks_collection_eval.py): nominal root positions, +-3 cm, and light ranges.
EVAL_NOMINAL = {"green_block": (3.45, 0.82), "blue_block": (3.33, 0.82), "red_block": (3.39, 0.72)}
EVAL_HALF_RANGE = 0.03
EVAL_LIGHT = {"intensity": (2500.0, 8000.0), "color_temperature": (3000.0, 6500.0)}

# Near-stationary frame: every joint target and every joint moves less than this per frame (rad or m).
IDLE_STEP = 5e-4
LONG_PAUSE_FRAMES = 30  # 0.5 s at 60 fps

# Reference palette (dataviz skill, light mode): series slots 1 and 2, text and grid inks.
SERIES_1, SERIES_2 = "#257de0", "#f47230"
TEXT_PRIMARY, TEXT_SECONDARY, GRID = "#191919", "#666666", "#e3e3e3"

CP = "http://taica.course/cp/ontology#"


# ---- Inputs --------------------------------------------------------------------------------------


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


def load_profile_module():
    """simulator.datagen.collection_profile by path: it is plain Python, and the general environment lacks the simulator package."""
    path = ROOT / "packages/simulator/src/simulator/datagen/collection_profile.py"
    spec = importlib.util.spec_from_file_location("toy_blocks_collection_profile", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_specs(spec_dir: Path) -> dict:
    """Object-position, lighting and reference requirements of every spec file in ``spec_dir``."""
    from rdflib import Graph, Namespace
    from rdflib.namespace import RDF

    cp = Namespace(CP)
    pose, light, refs = [], [], []
    for path in sorted(spec_dir.glob("*.ttl")):
        g = Graph().parse(path, format="turtle")
        for req in g.subjects(RDF.type, cp.ObjectPositionRequirement):
            area = g.value(req, cp.hasAreaConfiguration)
            grid = g.value(area, cp.hasCoverageGrid)
            pose.append(
                {
                    "spec": path.stem,
                    "object": str(g.value(g.value(req, cp.hasTaskObject), cp.name)),
                    "x": (Decimal(str(g.value(area, cp.areaXMin))), Decimal(str(g.value(area, cp.areaXMax)))),
                    "y": (Decimal(str(g.value(area, cp.areaYMin))), Decimal(str(g.value(area, cp.areaYMax)))),
                    "n": (int(g.value(grid, cp.numCellW)), int(g.value(grid, cp.numCellH))),
                    "min": int(g.value(req, cp.minEpisodesPerCell)),
                }
            )
        for req in g.subjects(RDF.type, cp.LightingRequirement):
            light.append(
                {
                    "spec": path.stem,
                    "light": str(g.value(req, cp.lightName)),
                    "x": (Decimal(str(g.value(req, cp.intensityMin))), Decimal(str(g.value(req, cp.intensityMax)))),
                    "y": (Decimal(str(g.value(req, cp.colorTemperatureMin))), Decimal(str(g.value(req, cp.colorTemperatureMax)))),
                    "n": (int(g.value(req, cp.numBinsIntensity)), int(g.value(req, cp.numBinsColorTemperature))),
                    "min": int(g.value(req, cp.minEpisodesPerCell)),
                }
            )
        for req in g.subjects(RDF.type, cp.ColorReferenceRequirement):
            default_min = g.value(req, cp.minEpisodesPerReference)
            for ref in g.objects(req, cp.hasReference):
                kind = "name" if (ref, RDF.type, cp.NameReference) in g else "color"
                own = g.value(ref, cp.minEpisodesPerReference)
                refs.append(
                    {
                        "spec": path.stem,
                        "object": str(g.value(g.value(req, cp.hasTaskObject), cp.name)),
                        "form": kind,
                        "phrase": str(g.value(ref, cp.phrase)),
                        "min": int(own if own is not None else default_min),
                    }
                )
    return {"pose": pose, "light": light, "references": refs}


def grid_counts(points: list[tuple[float, float]], req: dict) -> np.ndarray:
    """counts[j][i] of ``points`` in the cells of ``req`` (same lattice as the verifier)."""
    (x0, x1), (y0, y1), (nx, ny) = req["x"], req["y"], req["n"]
    counts = np.zeros((ny, nx), dtype=int)
    for x, y in points:
        if not (math.isfinite(x) and math.isfinite(y)):
            continue
        i = lattice_index(Decimal(str(x)), x0, x1, nx)
        j = lattice_index(Decimal(str(y)), y0, y1, ny)
        if 0 <= i < nx and 0 <= j < ny:
            counts[j, i] += 1
    return counts


def cell_bounds(req: dict, i: int, j: int) -> tuple[float, float, float, float]:
    (x0, x1), (y0, y1), (nx, ny) = req["x"], req["y"], req["n"]
    fx0, fx1, fy0, fy1 = float(x0), float(x1), float(y0), float(y1)
    return (fx0 + i * (fx1 - fx0) / nx, fx0 + (i + 1) * (fx1 - fx0) / nx, fy0 + j * (fy1 - fy0) / ny, fy0 + (j + 1) * (fy1 - fy0) / ny)


def read_motion(root: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """episode -> (action, observation.state), frames in order."""
    tables = []
    for shard in sorted((root / "data").glob("**/*.parquet")):
        names = set(pq.read_schema(shard).names)
        if not {"action", "observation.state"} <= names:
            return {}
        tables.append(pq.read_table(shard, columns=["episode_index", "frame_index", "action", "observation.state"]))
    if not tables:
        return {}
    table = pa.concat_tables(tables)
    episodes = table.column("episode_index").to_numpy()
    frames = table.column("frame_index").to_numpy()

    def matrix(column: pa.ChunkedArray) -> np.ndarray:
        array = column.combine_chunks()
        return array.flatten().to_numpy(zero_copy_only=False).reshape(len(array), -1).astype(np.float32)

    action, state = matrix(table.column("action")), matrix(table.column("observation.state"))
    order = np.lexsort((frames, episodes))
    episodes, action, state = episodes[order], action[order], state[order]
    result = {}
    for episode in np.unique(episodes):
        mask = episodes == episode
        result[int(episode)] = (action[mask], state[mask])
    return result


def idle_stats(motion: dict[int, tuple[np.ndarray, np.ndarray]]) -> dict:
    per_episode = {}
    for episode, (action, state) in motion.items():
        if len(action) < 2:
            continue
        still = (np.abs(np.diff(action, axis=0)).max(axis=1) < IDLE_STEP) & (np.abs(np.diff(state, axis=0)).max(axis=1) < IDLE_STEP)
        # Frames inside pauses of at least LONG_PAUSE_FRAMES.
        long_frames, run = 0, 0
        for flag in np.append(still, False):
            if flag:
                run += 1
            else:
                long_frames += run if run >= LONG_PAUSE_FRAMES else 0
                run = 0
        per_episode[episode] = {"frames": int(len(action)), "idle_fraction": float(still.mean()), "long_pause_fraction": long_frames / len(still)}
    if not per_episode:
        return {}
    idle = np.array([v["idle_fraction"] for v in per_episode.values()])
    long = np.array([v["long_pause_fraction"] for v in per_episode.values()])
    return {
        "threshold_per_frame": IDLE_STEP,
        "long_pause_frames": LONG_PAUSE_FRAMES,
        "mean_idle_fraction": float(idle.mean()),
        "mean_long_pause_fraction": float(long.mean()),
        "per_episode": per_episode,
    }


# ---- Figures -------------------------------------------------------------------------------------


def _style(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, color=TEXT_PRIMARY, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=TEXT_SECONDARY, fontsize=9)
    ax.set_ylabel(ylabel, color=TEXT_SECONDARY, fontsize=9)
    ax.tick_params(colors=TEXT_SECONDARY, labelsize=8, length=0)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for spine in ax.spines.values():
        spine.set_visible(False)


def _rect(ax, x0, x1, y0, y1, **kwargs):
    from matplotlib.patches import Rectangle

    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, **kwargs))


def _limits(points, rects, pad=0.02):
    xs = [p[0] for p in points] + [v for r in rects for v in r[:2]]
    ys = [p[1] for p in points] + [v for r in rects for v in r[2:]]
    return (min(xs) - pad, max(xs) + pad), (min(ys) - pad, max(ys) + pad)


def plot_positions(path: Path, positions: dict[str, list[tuple[float, float]]], specs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    fig, axes = plt.subplots(1, len(BLOCKS), figsize=(5 * len(BLOCKS), 4.8), constrained_layout=True)
    spec_styles = {}
    for ax, name in zip(axes, BLOCKS):
        points = positions.get(name, [])
        rects = []
        cx, cy = EVAL_NOMINAL[name]
        eval_rect = (cx - EVAL_HALF_RANGE, cx + EVAL_HALF_RANGE, cy - EVAL_HALF_RANGE, cy + EVAL_HALF_RANGE)
        rects.append(eval_rect)
        for k, req in enumerate(r for r in specs["pose"] if r["object"] == name):
            style = spec_styles.setdefault(req["spec"], ["-", ":", "-."][len(spec_styles) % 3])
            rect = (float(req["x"][0]), float(req["x"][1]), float(req["y"][0]), float(req["y"][1]))
            rects.append(rect)
            _rect(ax, *rect, edgecolor=TEXT_SECONDARY, linewidth=1.2, linestyle=style)
        _rect(ax, *eval_rect, edgecolor=TEXT_PRIMARY, linewidth=2, linestyle="--")
        if points:
            ax.scatter([p[0] for p in points], [p[1] for p in points], s=12, color=SERIES_1, alpha=0.7, linewidths=0)
        (xl, yl) = _limits(points or [(cx, cy)], rects)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_aspect("equal")
        _style(ax, f"{BLOCK_LABELS[name]} ({name}), {len(points)} episodes", "x (m, env-local)", "y (m, env-local)")
    handles = [Line2D([], [], color=TEXT_PRIMARY, linestyle="--", linewidth=2, label="public evaluation (nominal +-3 cm)")]
    handles += [Line2D([], [], color=TEXT_SECONDARY, linestyle=s, linewidth=1.2, label=f"spec area: {n}") for n, s in spec_styles.items()]
    handles += [Line2D([], [], color=SERIES_1, marker="o", linestyle="", markersize=5, label="episode start (root)")]
    fig.legend(handles=handles, loc="lower center", ncol=len(handles), frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle("Initial block positions", color=TEXT_PRIMARY, fontsize=13, x=0.01, ha="left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_lighting(path: Path, values: list[tuple[float, float]], specs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 4.8), constrained_layout=True)
    for req in specs["light"]:
        (x0, x1), (y0, y1), (nx, ny) = req["x"], req["y"], req["n"]
        for i in range(1, nx):
            v = float(x0) + i * (float(x1) - float(x0)) / nx
            ax.plot([v, v], [float(y0), float(y1)], color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
        for j in range(1, ny):
            v = float(y0) + j * (float(y1) - float(y0)) / ny
            ax.plot([float(x0), float(x1)], [v, v], color=TEXT_SECONDARY, linewidth=0.8, linestyle=":")
        _rect(ax, float(x0), float(x1), float(y0), float(y1), edgecolor=TEXT_PRIMARY, linewidth=2, linestyle="--")
    if values:
        ax.scatter([v[0] for v in values], [v[1] for v in values], s=14, color=SERIES_1, alpha=0.75, linewidths=0)
    _style(ax, f"Light per episode ({len(values)}); dashed: evaluation range, dotted: spec cells", "intensity", "color temperature (K)")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_idle(path: Path, idle: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fractions = [v["idle_fraction"] * 100 for v in idle["per_episode"].values()]
    fig, ax = plt.subplots(figsize=(6.4, 3.6), constrained_layout=True)
    ax.hist(fractions, bins=20, color=SERIES_1, edgecolor="white", linewidth=2)
    _style(ax, f"Near-stationary frames per episode (mean {idle['mean_idle_fraction']:.1%})", "% of the episode's frames", "episodes")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_attempts(path: Path, attempts: list[dict], specs: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, len(BLOCKS), figsize=(5 * len(BLOCKS), 4.8), constrained_layout=True)
    for ax, name in zip(axes, BLOCKS):
        ok = [a["object_position"][name][:2] for a in attempts if a.get("success") and name in a.get("object_position", {})]
        bad = [a["object_position"][name][:2] for a in attempts if not a.get("success") and name in a.get("object_position", {})]
        rects = []
        for req in (r for r in specs["pose"] if r["object"] == name):
            rect = (float(req["x"][0]), float(req["x"][1]), float(req["y"][0]), float(req["y"][1]))
            rects.append(rect)
            _rect(ax, *rect, edgecolor=TEXT_SECONDARY, linewidth=1, linestyle=":")
        if ok:
            ax.scatter([p[0] for p in ok], [p[1] for p in ok], s=14, color=SERIES_1, marker="o", alpha=0.6, linewidths=0, label=f"success ({len(ok)})")
        if bad:
            ax.scatter([p[0] for p in bad], [p[1] for p in bad], s=26, color=SERIES_2, marker="x", linewidths=1.6, label=f"failed ({len(bad)})")
        xl, yl = _limits(ok + bad or [EVAL_NOMINAL[name]], rects)
        ax.set_xlim(*xl)
        ax.set_ylim(*yl)
        ax.set_aspect("equal")
        rate = len(ok) / (len(ok) + len(bad)) if ok or bad else float("nan")
        _style(ax, f"{BLOCK_LABELS[name]}: start of every attempt ({rate:.0%} success)", "x (m, env-local)", "y (m, env-local)")
        ax.legend(frameon=False, fontsize=9, loc="upper right")
    fig.suptitle("State-machine attempts by start position (dotted: spec areas)", color=TEXT_PRIMARY, fontsize=13, x=0.01, ha="left")
    fig.savefig(path, dpi=130, bbox_inches="tight")
    plt.close(fig)


def plot_frames(path: Path, root: Path, episodes: list[int], tasks: dict[int, str]) -> str | None:
    """First and last frame of each camera for ``episodes``; returns an error message instead of raising."""
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        dataset = LeRobotDataset(f"{root.parent.name}/{root.name}", root=root)
        cameras = list(dataset.meta.camera_keys)
        columns = [(cam, which) for cam in cameras for which in ("first", "last")]
        fig, axes = plt.subplots(len(episodes), len(columns), figsize=(3.2 * len(columns), 2.6 * len(episodes)), squeeze=False, constrained_layout=True)
        for row, episode in enumerate(episodes):
            meta = dataset.meta.episodes[episode]
            index = {"first": int(meta["dataset_from_index"]), "last": int(meta["dataset_to_index"]) - 1}
            items = {which: dataset[i] for which, i in index.items()}
            for col, (cam, which) in enumerate(columns):
                image = items[which][cam].permute(1, 2, 0).cpu().numpy()
                ax = axes[row][col]
                ax.imshow(np.clip(image, 0, 1))
                ax.set_xticks([])
                ax.set_yticks([])
                for spine in ax.spines.values():
                    spine.set_visible(False)
                if row == 0:
                    ax.set_title(f"{cam.split('.')[-1]}: {which} frame", color=TEXT_PRIMARY, fontsize=10)
                if col == 0:
                    text = tasks.get(episode, "")
                    ax.set_ylabel(f"ep {episode}\n{text[:38]}{'...' if len(text) > 38 else ''}", color=TEXT_SECONDARY, fontsize=8)
        fig.savefig(path, dpi=100, bbox_inches="tight")
        plt.close(fig)
        return None
    except Exception as exc:  # the report must not fail because a video cannot be decoded
        return f"{type(exc).__name__}: {exc}"


# ---- Gap-filling profile -------------------------------------------------------------------------


def fill_profile(name: str, base_path: Path, base_scenario: str, pose_gaps: list[dict], light_gaps: list[dict], form_deficits: dict[str, int]) -> dict | None:
    """A profile whose scenarios put one block in one under-covered cell (weight = missing episodes) and the others in the base scenario's regions."""
    if not (pose_gaps or light_gaps or any(form_deficits.values())):
        return None
    profile_module = load_profile_module()
    base = json.loads(base_path.read_text(encoding="utf-8"))
    base_profile = profile_module.parse_profile(base, str(base_path))
    try:
        others = base_profile.scenario(base_scenario).regions
    except StopIteration:
        raise SystemExit(f"--fill-base-scenario '{base_scenario}' is not a scenario of {base_path}") from None

    scenarios = []
    for gap in pose_gaps:
        x0, x1, y0, y1 = gap["bounds"]
        regions = {obj: {"x": list(r.x), "y": list(r.y)} for obj, r in others.items()}
        regions[gap["object"]] = {"x": [round(x0, 4), round(x1, 4)], "y": [round(y0, 4), round(y1, 4)]}
        scenarios.append({"name": f"{gap['object']}_{gap['spec']}_c{gap['i']}_{gap['j']}", "weight": gap["missing"], "regions": regions})
    if not scenarios:  # only light or wording is short: keep the base scenarios
        scenarios = base["objects"]["scenarios"]

    profile = {
        "_comment": [
            f"Generated by scripts/toy_blocks/dataset_report.py for dataset '{name}' from {base_path.name}.",
            "Each scenario puts one block in a cell the specs count as short (weight = missing episodes);",
            f"the other blocks use the '{base_scenario}' regions of the base profile.",
        ],
        "profile_version": 1,
        "name": f"fill_{name}",
        "task": base.get("task", TASK),
        "description": f"Fills the coverage gaps of {name}.",
        "objects": {**{k: v for k, v in base["objects"].items() if k != "scenarios"}, "scenarios": scenarios},
    }
    for key in ("light", "reference_weights", "state_machine"):
        if key in base:
            profile[key] = base[key]
    if light_gaps:
        # The light is one range per profile: the bounding box of the short cells.
        profile["light"] = {
            **{k: v for k, v in base.get("light", {"name": "rect_light"}).items() if not k.startswith("_")},
            "intensity_range": [min(g["bounds"][0] for g in light_gaps), max(g["bounds"][1] for g in light_gaps)],
            "color_temperature_range": [min(g["bounds"][2] for g in light_gaps), max(g["bounds"][3] for g in light_gaps)],
        }
    if any(form_deficits.values()):
        total = sum(form_deficits.values())
        profile["reference_weights"] = {form: round((deficit + 1) / (total + len(form_deficits)), 3) for form, deficit in form_deficits.items()}
    profile_module.parse_profile(profile, "fill profile")  # raises if something is wrong
    return profile


# ---- Main ----------------------------------------------------------------------------------------


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Report on a Toy Blocks dataset and write a profile that fills its coverage gaps.")
    parser.add_argument("dataset", help="Dataset name under datasets/${HF_USER}/, or a dataset folder.")
    parser.add_argument("--specs", type=Path, default=ROOT / "my_specs/toy_blocks", help="Folder of spec files (default: my_specs/toy_blocks).")
    parser.add_argument("--attempt-log", type=Path, action="append", default=[], help="Attempt logs (default: <dataset>/collection_logs/*.jsonl).")
    parser.add_argument("--out", type=Path, help="Output folder (default: outputs/dataset_report/<name>).")
    parser.add_argument("--frames", type=int, default=0, help="Show first/last camera frames of this many episodes (decodes videos).")
    parser.add_argument("--fill-base", type=Path, default=ROOT / "collection_profiles/toy_blocks/v1_mix.json", help="Base profile of fill_profile.json.")
    parser.add_argument("--fill-base-scenario", default="broad", help="Scenario of the base profile whose regions the other blocks use.")
    args = parser.parse_args(argv)

    root = resolve_dataset(args.dataset)
    name = root.name
    out = args.out or ROOT / "outputs/dataset_report" / name
    out.mkdir(parents=True, exist_ok=True)
    info = json.loads((root / "meta/info.json").read_text())
    fps = int(info.get("fps") or 60)
    lines: list[str] = [f"# Dataset report: {name}", "", f"Folder: `{root}`", ""]
    summary: dict = {"dataset": name, "path": str(root)}

    try:
        placements = read_initial_placements(root)
    except DatasetError as exc:
        raise SystemExit(f"Cannot read {root}: {exc}")
    lengths = np.array([placements.frame_counts.get(e, 0) for e in placements.episode_indices], dtype=float) / fps
    summary["episodes"] = len(placements.episode_indices)
    summary["frames"] = int(info.get("total_frames") or 0)
    summary["hours"] = float(lengths.sum() / 3600)
    summary["episode_seconds"] = {"min": float(lengths.min()), "median": float(np.median(lengths)), "max": float(lengths.max())} if len(lengths) else {}
    lines += [
        "## Size",
        "",
        f"- Episodes: **{summary['episodes']}**, frames {summary['frames']} at {fps} fps ({summary['hours']:.2f} h)",
    ]
    if len(lengths):
        lines.append(f"- Episode length: min {lengths.min():.1f} s, median {np.median(lengths):.1f} s, max {lengths.max():.1f} s")
    cameras = sorted(k for k, v in info.get("features", {}).items() if v.get("dtype") == "video")
    lines += [f"- Cameras: {', '.join(cameras) or 'none'}", ""]

    specs = read_specs(args.specs)
    positions: dict[str, list[tuple[float, float]]] = {}
    for p in placements.placements:
        positions.setdefault(p.object_name, []).append((p.x, p.y))

    # Object positions: cells below the minimum.
    lines += ["## Initial block positions", "", "| Spec | Block | Grid | Min / cell | Cells met | Episodes inside the area |", "|---|---|---|---|---|---|"]
    pose_gaps = []
    summary["pose"] = []
    for req in specs["pose"]:
        counts = grid_counts(positions.get(req["object"], []), req)
        nx, ny = req["n"]
        met = int((counts >= req["min"]).sum())
        lines.append(f"| {req['spec']} | {req['object']} | {nx} x {ny} | {req['min']} | {met}/{nx * ny} | {int(counts.sum())} |")
        for j in range(ny):
            for i in range(nx):
                if counts[j, i] < req["min"]:
                    pose_gaps.append({"spec": req["spec"], "object": req["object"], "i": i, "j": j, "count": int(counts[j, i]), "missing": int(req["min"] - counts[j, i]), "bounds": cell_bounds(req, i, j)})
        summary["pose"].append({"spec": req["spec"], "object": req["object"], "cells_met": met, "cells": nx * ny, "counts": counts.tolist()})
    eval_inside = {}
    for obj, (cx, cy) in EVAL_NOMINAL.items():
        eval_inside[obj] = sum(abs(x - cx) <= EVAL_HALF_RANGE and abs(y - cy) <= EVAL_HALF_RANGE for x, y in positions.get(obj, []))
    summary["episodes_inside_eval_area"] = eval_inside
    lines += ["", "Episodes whose block starts inside the public evaluation's +-3 cm square: " + ", ".join(f"{k} {v}" for k, v in eval_inside.items()), ""]
    if pose_gaps:
        lines += [f"Cells below the minimum ({len(pose_gaps)}):", ""]
        for gap in pose_gaps[:40]:
            x0, x1, y0, y1 = gap["bounds"]
            lines.append(f"- {gap['spec']} / {gap['object']}: x {x0:.3f}..{x1:.3f}, y {y0:.3f}..{y1:.3f}: {gap['count']} episode(s), {gap['missing']} missing")
        if len(pose_gaps) > 40:
            lines.append(f"- ... {len(pose_gaps) - 40} more (summary.json)")
        lines.append("")
    summary["pose_gaps"] = pose_gaps

    # Lighting.
    lights = read_first_frame_vectors(root, LIGHTING_KEY_PREFIX, len(LIGHTING_NAMES))
    light_values = [v for v in lights.get("rect_light", {}).values() if all(math.isfinite(x) for x in v)]
    light_gaps = []
    lines += ["## Lighting", ""]
    if light_values:
        arr = np.array(light_values)
        lines.append(f"- Intensity {arr[:, 0].min():.0f}..{arr[:, 0].max():.0f}, color temperature {arr[:, 1].min():.0f}..{arr[:, 1].max():.0f} K")
        lo_i, hi_i = EVAL_LIGHT["intensity"]
        lo_t, hi_t = EVAL_LIGHT["color_temperature"]
        inside = int(((arr[:, 0] >= lo_i) & (arr[:, 0] <= hi_i) & (arr[:, 1] >= lo_t) & (arr[:, 1] <= hi_t)).sum())
        lines.append(f"- Inside the evaluation's ranges: {inside}/{len(arr)} episodes")
        for req in specs["light"]:
            counts = grid_counts([tuple(v) for v in light_values], req)
            nx, ny = req["n"]
            met = int((counts >= req["min"]).sum())
            lines.append(f"- Spec {req['spec']}: {met}/{nx * ny} cells with >= {req['min']} episodes; counts (rows: temperature low->high): {counts.tolist()}")
            for j in range(ny):
                for i in range(nx):
                    if counts[j, i] < req["min"]:
                        light_gaps.append({"i": i, "j": j, "count": int(counts[j, i]), "missing": int(req["min"] - counts[j, i]), "bounds": cell_bounds(req, i, j)})
    else:
        lines.append("- No lighting.rect_light column.")
    lines.append("")
    summary["light_gaps"] = light_gaps

    # Task wording.
    tasks = read_episode_tasks(root)
    lines += ["## Task wording", ""]
    form_counts: dict[str, Counter] = {}
    for ref in specs["references"]:
        n = sum(contains_phrase(text, ref["phrase"]) for text in tasks.values())
        form_counts.setdefault(ref["form"], Counter())[ref["object"]] = n
        lines.append(f"- \"{ref['phrase']}\" ({ref['object']}, {ref['form']}): {n} episodes (spec minimum {ref['min']})")
    form_deficits = {}
    for form in form_counts:
        needed = max((r["min"] for r in specs["references"] if r["form"] == form), default=0)
        form_deficits[form] = max(0, needed - min(form_counts[form].values()))
    distinct = Counter(tasks.values())
    lines += [f"- {len(distinct)} distinct task texts; most common:"] + [f"  - {n} x \"{t}\"" for t, n in distinct.most_common(4)] + [""]
    summary["reference_counts"] = {form: dict(c) for form, c in form_counts.items()}

    # Motion.
    idle = idle_stats(read_motion(root))
    lines += ["## Motion", ""]
    if idle:
        lines += [
            f"- Near-stationary frames (every joint and target moves < {IDLE_STEP} per frame): mean {idle['mean_idle_fraction']:.1%} per episode",
            f"- Frames inside pauses of >= {LONG_PAUSE_FRAMES / fps:.1f} s: mean {idle['mean_long_pause_fraction']:.1%} per episode",
            "  (long pauses teach a policy to stand still; the adaptive state-machine phases shorten them)",
            "",
        ]
        plot_idle(out / "idle.png", idle)
    else:
        lines += ["- No action / observation.state columns.", ""]
    summary["idle"] = {k: v for k, v in idle.items() if k != "per_episode"}

    # Attempt logs.
    logs = args.attempt_log or sorted((root / "collection_logs").glob("*.jsonl"))
    lines += ["## State-machine attempts", ""]
    if logs:
        sessions = attempt_stats.load_sessions(logs)
        stats = attempt_stats.summarize(sessions)
        summary["attempts"] = stats
        lines += ["```", attempt_stats.format_summary(stats), "```", ""]
        attempts = [a for s in sessions for a in s.attempts]
        if attempts:
            plot_attempts(out / "attempts.png", attempts, specs)
    else:
        lines += ["No attempt logs (record with scripts/toy_blocks/collect.sh, or pass --attempt-log).", ""]

    plot_positions(out / "positions.png", positions, specs)
    if light_values:
        plot_lighting(out / "lighting.png", light_values, specs)
    if args.frames > 0 and placements.episode_indices:
        chosen = sorted(set(np.linspace(0, len(placements.episode_indices) - 1, min(args.frames, len(placements.episode_indices))).round().astype(int)))
        error = plot_frames(out / "frames.png", root, [placements.episode_indices[i] for i in chosen], tasks)
        if error:
            print(f"warning: frames.png not written: {error}", file=sys.stderr)

    # Gap-filling profile.
    profile = fill_profile(name, args.fill_base, args.fill_base_scenario, pose_gaps, light_gaps, form_deficits)
    lines += ["## Next session", ""]
    if profile:
        path = out / "fill_profile.json"
        path.write_text(json.dumps(profile, indent=2) + "\n", encoding="utf-8")
        missing = sum(g["missing"] for g in pose_gaps) or sum(g["missing"] for g in light_gaps) or sum(form_deficits.values())
        rate = (summary.get("attempts") or {}).get("success_rate") or 0.7
        attempts_needed = int(math.ceil(missing / max(rate, 0.05) * 1.3))
        summary["fill_profile"] = str(path)
        lines += [
            f"{missing} episodes are missing in short cells. `{path.relative_to(ROOT) if path.is_relative_to(ROOT) else path}` targets them;",
            f"with a success rate of {rate:.0%} and 30% margin, about {attempts_needed} attempts:",
            "",
            "```bash",
            f"bash scripts/toy_blocks/collect.sh --name {name} --profile {path.relative_to(ROOT) if path.is_relative_to(ROOT) else path} --attempts {attempts_needed} --seed <new seed>",
            "```",
            "",
        ]
    else:
        lines += ["Every spec requirement is met; no gap-filling profile needed.", ""]

    figures = [p.name for p in sorted(out.glob("*.png"))]
    lines += ["## Figures", ""] + [f"- ![{f}]({f})" for f in figures] + [""]
    (out / "report.md").write_text("\n".join(lines), encoding="utf-8")
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    print("\n".join(lines))
    print(f"Written to {out}/")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
