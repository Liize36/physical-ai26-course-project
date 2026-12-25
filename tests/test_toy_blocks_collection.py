"""Toy Blocks data collection: collection profiles, the team's specs, attempt statistics and the dataset report (no simulator)."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import random
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from data_verification import ingest_dataset, verify_store
from data_verification.dataset import (
    LIGHTING_KEY_PREFIX,
    LIGHTING_NAMES,
    OBJECT_COLOR_KEY_PREFIX,
    OBJECT_COLOR_NAMES,
    OBJECT_POSITION_KEY_PREFIX,
    OBJECT_POSITION_NAMES,
)

ROOT = Path(__file__).resolve().parents[1]
PROFILE_DIR = ROOT / "collection_profiles" / "toy_blocks"
SPEC_DIR = ROOT / "my_specs" / "toy_blocks"
BLOCKS = ("green_block", "blue_block", "red_block")
TASK = "HCIS-ToyBlocksCollection-SingleArm-v0"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


cp = _load("toy_blocks_test_collection_profile", ROOT / "packages/simulator/src/simulator/datagen/collection_profile.py")
attempt_stats = _load("attempt_stats", ROOT / "scripts/toy_blocks/attempt_stats.py")
report = _load("toy_blocks_test_dataset_report", ROOT / "scripts/toy_blocks/dataset_report.py")


def eval_nominal_positions() -> dict[str, tuple[float, float]]:
    """Block init positions of eval/toy_blocks_collection_eval.py, read with ast (the file needs Isaac Lab to import)."""
    tree = ast.parse((ROOT / "eval/toy_blocks_collection_eval.py").read_text(encoding="utf-8"))
    found = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names = [t.id for t in targets if isinstance(t, ast.Name)]
            if not names or names[0] not in BLOCKS or node.value is None:
                continue
            for inner in ast.walk(node.value):
                if isinstance(inner, ast.keyword) and inner.arg == "pos" and isinstance(inner.value, ast.Tuple):
                    found[names[0]] = tuple(ast.literal_eval(inner.value))[:2]
    return found


# ---- Profiles -------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", sorted(PROFILE_DIR.glob("*.json")), ids=lambda p: p.name)
def test_shipped_profiles_are_valid_and_separable(path: Path) -> None:
    profile = cp.load_profile(path)
    assert profile.task == TASK
    assert sorted(profile.object_names) == sorted(BLOCKS)
    stats = cp.profile_stats(profile, samples=1500)
    assert all(v == 0 for v in stats["unseparated"].values()), stats
    assert all(v > 0.3 for v in stats["single_draw_acceptance"].values()), stats


def test_report_constants_match_the_evaluation_file() -> None:
    assert eval_nominal_positions() == report.EVAL_NOMINAL


def test_eval_dense_scenario_contains_the_evaluation_area() -> None:
    profile = cp.load_profile(PROFILE_DIR / "v1_mix.json")
    dense = profile.scenario("eval_dense")
    for name, (x, y) in eval_nominal_positions().items():
        region = dense.regions[name]
        assert region.contains(x - 0.03, y - 0.03) and region.contains(x + 0.03, y + 0.03), name


def test_centre_distance_rule_keeps_almost_every_evaluation_layout() -> None:
    """The evaluation separates roots by 8 cm; our rule separates centres. Layouts it allows must stay in our distribution."""
    profile = cp.load_profile(PROFILE_DIR / "v1_mix.json")
    nominal = eval_nominal_positions()
    rng = random.Random(0)
    total = rejected = 0
    while total < 20000:
        layout = {k: (x + rng.uniform(-0.03, 0.03), y + rng.uniform(-0.03, 0.03)) for k, (x, y) in nominal.items()}
        roots = list(layout.values())
        if min(math.dist(a, b) for i, a in enumerate(roots) for b in roots[i + 1 :]) < 0.08:
            continue
        total += 1
        rejected += cp.min_pair_distance(layout, profile.center_offsets) < profile.min_center_distance
    assert rejected / total < 0.005


def test_profiles_match_the_object_pose_specs() -> None:
    """The specs check exactly the regions the profile samples."""
    profile = cp.load_profile(PROFILE_DIR / "v1_mix.json")
    specs = report.read_specs(SPEC_DIR)
    by_spec = {(r["spec"], r["object"]): r for r in specs["pose"]}
    for spec_name, scenario in (("object_pose", "eval_dense"), ("object_pose_broad", "broad")):
        for name, region in profile.scenario(scenario).regions.items():
            req = by_spec[(spec_name, name)]
            assert (float(req["x"][0]), float(req["x"][1])) == region.x, (spec_name, name)
            assert (float(req["y"][0]), float(req["y"][1])) == region.y, (spec_name, name)


def test_sample_layout_stays_in_regions_and_apart() -> None:
    profile = cp.load_profile(PROFILE_DIR / "v1_mix.json")
    rng = random.Random(3)
    seen = set()
    for _ in range(500):
        scenario_name, layout, separated = cp.sample_layout(rng, profile)
        seen.add(scenario_name)
        assert separated
        regions = profile.scenario(scenario_name).regions
        assert all(regions[n].contains(*xy) for n, xy in layout.items())
        assert cp.min_pair_distance(layout, profile.center_offsets) >= profile.min_center_distance
    assert seen == {"eval_dense", "broad"}


def test_parse_profile_reports_every_problem() -> None:
    data = json.loads((PROFILE_DIR / "v1_mix.json").read_text(encoding="utf-8"))
    data["colour"] = 1
    data["objects"]["scenarios"][0]["regions"]["green_block"]["x"] = [3.5, 3.4]
    del data["objects"]["scenarios"][1]["regions"]["red_block"]
    data["state_machine"] = {"adaptive_phases": "yes", "speed": 2, "perturbation_cm": 9, "perturbation_prob": True}
    data["reference_weights"] = {"name": -1}
    with pytest.raises(cp.ProfileError) as exc:
        cp.parse_profile(data, "test")
    text = "\n".join(exc.value.errors)
    for needle in (
        "colour",
        "min < max",
        "same objects",
        "adaptive_phases must be bool",
        "unknown state_machine option 'speed'",
        "perturbation_cm must be in",
        "perturbation_prob must be a number",
        "reference_weights",
    ):
        assert needle in text, (needle, text)


def test_push_options() -> None:
    profile = cp.load_profile(PROFILE_DIR / "v1_mix_perturb.json")
    assert profile.state_machine == {"adaptive_phases": True, "perturbation_cm": 1.5, "perturbation_prob": 0.5}
    data = json.loads((PROFILE_DIR / "v1_mix.json").read_text(encoding="utf-8"))
    data["state_machine"] = {"perturbation_cm": 1}  # an integer is accepted and stored as a float
    assert cp.parse_profile(data).state_machine == {"perturbation_cm": 1.0}
    assert isinstance(cp.parse_profile(data).state_machine["perturbation_cm"], float)
    data["state_machine"] = {"perturbation_prob": 0.5}
    with pytest.raises(cp.ProfileError, match="no effect without"):
        cp.parse_profile(data)


def test_retry_options() -> None:
    profile = cp.load_profile(PROFILE_DIR / "v2_retry.json")
    assert profile.state_machine == {"adaptive_phases": True, "perturbation_cm": 1.5, "perturbation_prob": 0.5, "retry_prob": 1.0}
    # v2_retry differs from the profile v1 was recorded with only in the retries, so the datasets can be combined.
    v1 = json.loads((PROFILE_DIR / "v1_mix_perturb.json").read_text(encoding="utf-8"))
    v2 = json.loads((PROFILE_DIR / "v2_retry.json").read_text(encoding="utf-8"))
    for key in ("task", "objects", "light", "reference_weights"):
        assert v2[key] == v1[key], key
    data = json.loads((PROFILE_DIR / "v1_mix.json").read_text(encoding="utf-8"))
    data["state_machine"] = {"retry_prob": 1}
    assert cp.parse_profile(data).state_machine == {"retry_prob": 1.0}
    for bad in (1.5, -0.1, True, "0.5"):
        data["state_machine"] = {"retry_prob": bad}
        with pytest.raises(cp.ProfileError, match="retry_prob"):
            cp.parse_profile(data)


def _state_machine_parts() -> dict:
    """The retry constants and pure helpers of the state machine, read with ast (the module needs Isaac Lab to import)."""
    torch = pytest.importorskip("torch")
    path = ROOT / "packages/simulator/src/simulator/datagen/state_machine/toy_blocks_collection.py"
    names = {"_RETRY_SIDE_M", "_RETRY_BACKOFF_Z", "_GRASP_YAW_OFFSET_PER_OBJECT", "_miss_offset_w", "_yaw_from_quat_wxyz", "_descent_stopped", "_RETRY_DESCENT_TOL"}
    nodes = []
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        targets = node.targets if isinstance(node, ast.Assign) else [getattr(node, "target", None)]
        if getattr(node, "name", None) in names or any(isinstance(t, ast.Name) and t.id in names for t in targets):
            nodes.append(node)
    scope = {"torch": torch, "math": math}
    exec(compile(ast.Module(body=nodes, type_ignores=[]), str(path), "exec"), scope)  # noqa: S102
    assert names <= set(scope)
    return scope


def test_retry_miss_clears_the_block() -> None:
    sm = _state_machine_parts()
    # Measured reach of each block past the grasp point (m), toward - and + along its grasp axis (see _RETRY_SIDE_M).
    reach = {"green_block": (0.010, 0.046), "blue_block": (0.044, 0.057), "red_block": (0.051, 0.032)}
    half_finger = 0.010
    assert set(sm["_RETRY_SIDE_M"]) == set(BLOCKS)
    for name, (low, high) in sm["_RETRY_SIDE_M"].items():
        assert low < high and low * high > 0, name  # one side only
        minus, plus = reach[name]
        assert (low > 0) == (plus < minus), name  # the shorter side
        assert min(abs(low), abs(high)) >= min(minus, plus) + half_finger + 0.005, name
        assert max(abs(low), abs(high)) < 0.08, name  # below the smallest distance between two block centres
    # Back-off: fingertips (11.3 cm below the hand frame) at least 5 cm above the highest block top (3.5 cm above its root).
    assert sm["_RETRY_BACKOFF_Z"] - 0.113 - 0.035 >= 0.05


def test_retry_miss_turns_with_the_block() -> None:
    sm = _state_machine_parts()
    torch = sm["torch"]
    yaws = torch.tensor([0.0, 0.7, math.pi / 2, math.pi, -2.0])
    quats = torch.stack((torch.cos(yaws / 2), torch.zeros(5), torch.zeros(5), torch.sin(yaws / 2)), dim=-1)
    measured = sm["_yaw_from_quat_wxyz"](quats)
    for name, yaw_offset in sm["_GRASP_YAW_OFFSET_PER_OBJECT"].items():
        distance = torch.full((5,), sm["_RETRY_SIDE_M"][name][0])
        offset = sm["_miss_offset_w"](measured, yaw_offset, distance)
        assert torch.all(offset[:, 2] == 0.0)  # at the normal grasp height
        assert torch.allclose(torch.linalg.norm(offset, dim=-1), distance.abs())
        # Back in the block's frame every env has the same offset: along the grasp axis, on the same side.
        c, s = torch.cos(yaws), torch.sin(yaws)
        local = torch.stack((c * offset[:, 0] + s * offset[:, 1], -s * offset[:, 0] + c * offset[:, 1]), dim=-1)
        expected = distance[0] * torch.tensor([math.cos(yaw_offset), math.sin(yaw_offset)])
        assert torch.allclose(local, expected.expand(5, 2), atol=1e-6), name


def test_retry_second_approach_waits_for_every_env() -> None:
    sm = _state_machine_parts()
    torch, tol = sm["torch"], sm["_RETRY_DESCENT_TOL"]
    lowest = torch.tensor([0.50, 0.48])
    assert not sm["_descent_stopped"](lowest, torch.tensor([0.50, 0.478]), tol)  # one env still 2 mm per step down
    assert sm["_descent_stopped"](lowest, torch.tensor([0.50, 0.4799]), tol)  # both at rest (0.1 mm creep)
    assert sm["_descent_stopped"](lowest, torch.tensor([0.51, 0.48]), tol)  # pushed up again: not descending


def test_attempt_stats_retries(tmp_path: Path) -> None:
    rows = [
        # planned miss that missed, then succeeded / failed; planned miss that grasped after all; no retry
        {"retry_block": "green_block", "retry_miss": "side", "retry_missed": True, "success": True},
        {"retry_block": "green_block", "retry_miss": "high", "retry_missed": True, "success": False},
        {"retry_block": "blue_block", "retry_miss": "side", "retry_missed": False, "success": False},
        {"retry_block": None, "success": True},
    ]
    log = tmp_path / "r.jsonl"
    lines = [{"type": "session", "seed": 1, "num_envs": 4}]
    lines += [{"type": "attempt", "attempt": k + 1, "env_id": k, "steps": 2700, "seconds": 60.0, **row} for k, row in enumerate(rows)]
    log.write_text("".join(json.dumps(r) + "\n" for r in lines))
    summary = attempt_stats.summarize(attempt_stats.load_sessions([log]))
    retries = summary["retries"]
    assert (retries["planned"], retries["missed"]) == (3, 2)
    assert retries["retry_success_rate"] == 0.5
    assert retries["share_of_recorded_with_retry"] == 0.5  # 1 recorded with a retry, 1 without
    assert retries["by_block"]["blue_block"] == {"planned": 1, "missed": 0, "recorded": 0, "retry_success_rate": None}
    assert "Grasp retries" in attempt_stats.format_summary(summary)
    # Logs without retries have no retry section.
    plain = write_attempt_log(tmp_path / "p.jsonl", [[("broad", True)]])
    assert attempt_stats.summarize(attempt_stats.load_sessions([plain]))["retries"] is None


def test_comment_keys_are_allowed() -> None:
    data = json.loads((PROFILE_DIR / "v1_mix.json").read_text(encoding="utf-8"))
    data["_note"] = "x"
    data["objects"]["_note"] = "x"
    data["objects"]["scenarios"][0]["_note"] = "x"
    data["state_machine"]["_note"] = "x"
    assert cp.parse_profile(data).state_machine == {"adaptive_phases": False}


def _fake_task_cfg():
    def reset_objects_apart():
        pass

    def randomize_light():
        pass

    def choose_object_references():
        pass

    def term(func, params):
        return SimpleNamespace(func=func, params=params)

    events = SimpleNamespace()
    # Same order as the task configuration (domain_randomization names them domain_randomize_<i>).
    events.domain_randomize_0 = term(reset_objects_apart, {"pose_ranges": {n: {} for n in BLOCKS}, "min_distance": 0.08})
    events.domain_randomize_1 = term(randomize_light, {"asset_cfg": SimpleNamespace(name="rect_light"), "intensity_range": (4500.0, 5500.0), "color_temperature_range": (5300.0, 5900.0)})
    events.domain_randomize_2 = term(choose_object_references, {"weights": {"name": 0.99, "color": 0.01}})
    scene = SimpleNamespace(**{n: SimpleNamespace(init_state=SimpleNamespace(pos=(3.0, 1.0, 0.45))) for n in BLOCKS})
    refs = {"green_block": {"name": "bridge", "color": "green object"}, "blue_block": {"name": "cylinder", "color": "blue object"}, "red_block": {"name": "triangle", "color": "red object"}}
    return SimpleNamespace(scene=scene, events=events, tracked_object_names=list(BLOCKS), object_references=refs, reference_weights={"name": 0.99, "color": 0.01}, task_description_template="")


def test_apply_profile_replaces_the_reset_event_in_place(monkeypatch) -> None:
    fake = ModuleType("simulator.datagen.profile_events")
    fake.profile_reset_term = lambda raw: SimpleNamespace(func=SimpleNamespace(__name__="reset_objects_from_profile"), params={"profile": raw})
    monkeypatch.setitem(sys.modules, "simulator", ModuleType("simulator"))
    monkeypatch.setitem(sys.modules, "simulator.datagen", ModuleType("simulator.datagen"))
    monkeypatch.setitem(sys.modules, "simulator.datagen.profile_events", fake)

    cfg = _fake_task_cfg()
    profile = cp.load_profile(PROFILE_DIR / "v1_mix_adaptive.json")
    summary = cp.apply_profile(cfg, profile, task_id=TASK)

    assert list(vars(cfg.events)) == ["domain_randomize_0", "domain_randomize_1", "domain_randomize_2"]
    assert cfg.events.domain_randomize_0.params["profile"]["name"] == "v1_mix_adaptive"
    assert summary["replaced_event"] == "domain_randomize_0"
    assert cfg.events.domain_randomize_1.params["intensity_range"] == (2000.0, 9000.0)
    assert cfg.events.domain_randomize_1.params["color_temperature_range"] == (2700.0, 7000.0)
    assert cfg.events.domain_randomize_2.params["weights"] == {"name": 0.5, "color": 0.5}
    assert cfg.reference_weights == {"name": 0.5, "color": 0.5}
    assert cfg.state_machine_options == {"adaptive_phases": True}
    spawn = {n: getattr(cfg.scene, n).init_state.pos for n in BLOCKS}
    assert all(p[2] == 0.45 for p in spawn.values())
    assert cp.min_pair_distance({n: p[:2] for n, p in spawn.items()}, profile.center_offsets) >= profile.min_center_distance

    with pytest.raises(cp.ProfileError, match="not HCIS-Other"):
        cp.apply_profile(_fake_task_cfg(), profile, task_id="HCIS-Other")


# ---- Synthetic dataset and attempt log -----------------------------------------------------------


def write_toy_dataset(root: Path, episodes: int = 24, frames: int = 40, seed: int = 0) -> Path:
    """A LeRobot v3 layout like the recorder's: block positions, light, colors, tasks, action and state."""
    profile = cp.load_profile(PROFILE_DIR / "v1_mix.json")
    rng = random.Random(seed)
    features = {
        "action": {"dtype": "float32", "shape": [9], "names": None},
        "observation.state": {"dtype": "float32", "shape": [9], "names": None},
        f"{LIGHTING_KEY_PREFIX}rect_light": {"dtype": "float32", "shape": [2], "names": LIGHTING_NAMES},
        **{f"{OBJECT_POSITION_KEY_PREFIX}{n}": {"dtype": "float32", "shape": [3], "names": OBJECT_POSITION_NAMES} for n in BLOCKS},
        **{f"{OBJECT_COLOR_KEY_PREFIX}{n}": {"dtype": "float32", "shape": [3], "names": OBJECT_COLOR_NAMES} for n in BLOCKS},
    }
    (root / "meta").mkdir(parents=True)
    (root / "meta" / "info.json").write_text(json.dumps({"codebase_version": "v3.0", "fps": 60, "robot_type": "franka_panda", "total_episodes": episodes, "total_frames": episodes * frames, "features": features}))
    texts = ["put the bridge, the cylinder and the triangle into the box.", "put the green object, the blue object and the red object into the box."]
    pq.write_table(pa.table({"task_index": [0, 1], "__index_level_0__": texts}), root / "meta" / "tasks.parquet")
    columns: dict[str, list] = {"episode_index": [], "frame_index": [], "task_index": [], **{k: [] for k in features}}
    colors = {"green_block": [0.1, 0.8, 0.1], "blue_block": [0.1, 0.1, 0.8], "red_block": [0.8, 0.1, 0.1]}
    for episode in range(episodes):
        _, layout, _ = cp.sample_layout(rng, profile)
        light = [rng.uniform(2000, 9000), rng.uniform(2700, 7000)]
        for frame in range(frames):
            moving = frame < 10  # 10 moving frames, then the arm stands still
            joint = 0.01 * min(frame, 10)
            columns["episode_index"].append(episode)
            columns["frame_index"].append(frame)
            columns["task_index"].append(episode % 2)
            columns["action"].append([joint + (0.01 if moving else 0.0)] * 9)
            columns["observation.state"].append([joint] * 9)
            columns[f"{LIGHTING_KEY_PREFIX}rect_light"].append(light)
            for n in BLOCKS:
                columns[f"{OBJECT_POSITION_KEY_PREFIX}{n}"].append([*layout[n], 0.40])
                columns[f"{OBJECT_COLOR_KEY_PREFIX}{n}"].append(colors[n])
    (root / "data" / "chunk-000").mkdir(parents=True)
    pq.write_table(pa.table(columns), root / "data" / "chunk-000" / "file-000.parquet")
    return root


def write_attempt_log(path: Path, sessions: list[list[tuple[str, bool]]], num_envs: int = 2) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = []
    for s, attempts in enumerate(sessions):
        lines.append({"type": "session", "seed": s, "num_envs": num_envs, "collection_profile": {"profile": "v1_mix"}})
        for k, (scenario, success) in enumerate(attempts):
            lines.append(
                {
                    "type": "attempt", "attempt": k + 1, "env_id": k % num_envs, "scenario": scenario, "reference_form": "name" if k % 2 else "color",
                    "object_position": {n: [3.4, 0.8 + 0.01 * k, 0.4] for n in BLOCKS}, "success": success, "steps": 2430, "seconds": 60.0,
                    "abort_reason": None if success else "failed_early", "stopped_at": "done" if success else "blue_block:3",
                }
            )
        lines.append({"type": "end", "attempts": len(attempts), "interrupted": False, "unseparated_layouts": 0})
    path.write_text("".join(json.dumps(r) + "\n" for r in lines))
    return path


def test_attempt_stats_summary(tmp_path: Path) -> None:
    log = write_attempt_log(tmp_path / "a.jsonl", [[("eval_dense", True), ("broad", False), ("broad", True), ("eval_dense", True)], [("broad", True), ("broad", True)]])
    summary = attempt_stats.summarize(attempt_stats.load_sessions([log]))
    assert (summary["sessions"], summary["attempts"], summary["successes"]) == (2, 6, 5)
    assert summary["by_scenario"]["broad"] == {"attempts": 4, "successes": 3, "rate": 0.75}
    assert summary["rounds"] == 3  # 2 envs: rounds (1,2), (3,4) and (1,2) of the second session
    assert summary["wall_hours"] == pytest.approx(3 * 60 / 3600)
    assert summary["failures_stopped_at"] == {"blue_block:3": 1}
    assert "success rate" in attempt_stats.format_summary(summary)


def test_my_specs_load_and_verify(tmp_path: Path) -> None:
    store, _ = ingest_dataset(write_toy_dataset(tmp_path / "ds"), tmp_path / "stores", task=TASK)
    result = verify_store(store, sorted(SPEC_DIR.glob("*.ttl")))
    assert result.checks  # spec errors would have raised StoreError
    text = json.dumps(result.to_dict(), default=str)
    for axis in ("object_pose", "image_augmentation", "object_property"):
        assert axis in text


def test_dataset_report_end_to_end(tmp_path: Path) -> None:
    dataset = write_toy_dataset(tmp_path / "user" / "toyblocks-test")
    write_attempt_log(dataset / "collection_logs" / "attempts_1.jsonl", [[("eval_dense", True), ("broad", False)]])
    out = tmp_path / "report"
    assert report.main([str(dataset), "--out", str(out)]) == 0
    for name in ("report.md", "summary.json", "positions.png", "lighting.png", "idle.png", "attempts.png", "fill_profile.json"):
        assert (out / name).is_file(), name
    summary = json.loads((out / "summary.json").read_text())
    assert summary["episodes"] == 24
    # 10 of 39 frame steps move, the rest stand still.
    assert summary["idle"]["mean_idle_fraction"] == pytest.approx(29 / 39, abs=0.03)
    assert summary["reference_counts"]["name"] == {n: 12 for n in BLOCKS}
    # 24 episodes cannot meet ">= 3 per cell" on 16 cells: the gaps become fill scenarios.
    fill = cp.load_profile(out / "fill_profile.json")
    assert fill.name == "fill_toyblocks-test"
    assert len(fill.scenarios) == len(summary["pose_gaps"])
    gap = summary["pose_gaps"][0]
    region = fill.scenarios[0].regions[gap["object"]]
    assert region.x == pytest.approx(tuple(gap["bounds"][:2]), abs=1e-4)
