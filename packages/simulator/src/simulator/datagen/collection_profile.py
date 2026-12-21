"""Collection profiles: data-collection settings applied to a task configuration at run time.

A profile is a JSON file (``collection_profiles/<task>/*.json``) that states, for one recording
session, where the objects start, which lighting and which task wording the episodes use, and
options of the state machine. ``scripts/datagen/generate.py --collection_profile <file>`` applies
it to the task configuration before the environment is built, so the task configuration itself
(and the evaluation files in ``eval/``) stay unchanged.

Object start positions are given as a weighted mixture of *scenarios*. Each episode draws one
scenario, then places every object uniformly inside that scenario's region for it (a rectangle of
root positions, env-local frame, metres: the frame of the ``object_position.<name>`` dataset columns
and of the verification specs). A layout is redrawn while two objects are closer than
``min_center_distance``, measured between the objects' geometric centres (root + ``center_offsets``),
because a root can sit at one end of an object (the toy cylinder's root is at one end of its 7 cm axis).

Example (see ``collection_profiles/toy_blocks/*.json`` for complete files)::

    {
      "profile_version": 1,
      "name": "v1_mix",
      "task": "HCIS-ToyBlocksCollection-SingleArm-v0",
      "objects": {
        "min_center_distance": 0.08,
        "max_retries": 200,
        "center_offsets": {"blue_block": [-0.036, 0.0]},
        "scenarios": [
          {"name": "eval_dense", "weight": 1.0,
           "regions": {"blue_block": {"x": [3.27, 3.39], "y": [0.76, 0.88]}, ...}}
        ]
      },
      "light": {"name": "rect_light", "intensity_range": [2000, 9000], "color_temperature_range": [2700, 7000]},
      "reference_weights": {"name": 0.5, "color": 0.5},
      "state_machine": {"adaptive_phases": false}
    }

``state_machine`` may also hold ``"perturbation_cm"`` and ``"perturbation_prob"``: pushes that make
recovery demonstrations (see the toy-blocks state machine; recording them needs the LeRobot recorder),
and ``"retry_prob"``: rounds in which one grasp deliberately misses and the arm backs off and grasps again.

Everything except ``objects`` is optional; a missing section keeps the task configuration's value.

The parsing and sampling code is plain Python (no Isaac Lab), so profiles can be checked anywhere::

    python packages/simulator/src/simulator/datagen/collection_profile.py collection_profiles/toy_blocks/v1_mix.json
"""

from __future__ import annotations

import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path

PROFILE_VERSION = 1

# Options the state machines read from ``env.cfg.state_machine_options`` (see the toy-blocks state machine).
KNOWN_STATE_MACHINE_OPTIONS: dict[str, type] = {
    "adaptive_phases": bool,
    "perturbation_cm": float,  # push size for recovery demonstrations, cm (0: off)
    "perturbation_prob": float,  # share of the travel phases that get a push (default 0.5 when pushes are on)
    "retry_prob": float,  # share of the rounds with one deliberately missed grasp and its retry (0: off)
}
# Allowed range of each numeric state-machine option.
_STATE_MACHINE_OPTION_RANGES: dict[str, tuple[float, float]] = {
    "perturbation_cm": (0.0, 5.0),
    "perturbation_prob": (0.0, 1.0),
    "retry_prob": (0.0, 1.0),
}

_NAME_RE = re.compile(r"^[A-Za-z0-9_.\-]+$")


class ProfileError(ValueError):
    """The profile cannot be used; ``errors`` lists every problem found."""

    def __init__(self, errors: list[str], source: str = "") -> None:
        self.errors = list(errors)
        where = f" in {source}" if source else ""
        super().__init__(f"Invalid collection profile{where}:\n" + "\n".join(f"  - {e}" for e in self.errors))


@dataclass(frozen=True)
class Region:
    """Rectangle of root positions (env-local frame, metres)."""

    x: tuple[float, float]
    y: tuple[float, float]

    @property
    def center(self) -> tuple[float, float]:
        return (0.5 * (self.x[0] + self.x[1]), 0.5 * (self.y[0] + self.y[1]))

    @property
    def area(self) -> float:
        return (self.x[1] - self.x[0]) * (self.y[1] - self.y[0])

    def contains(self, x: float, y: float) -> bool:
        return self.x[0] <= x <= self.x[1] and self.y[0] <= y <= self.y[1]


@dataclass(frozen=True)
class Scenario:
    name: str
    weight: float
    regions: dict[str, Region]


@dataclass
class CollectionProfile:
    name: str
    scenarios: list[Scenario]
    min_center_distance: float
    max_retries: int
    center_offsets: dict[str, tuple[float, float]]
    task: str | None = None
    description: str = ""
    light: dict | None = None
    reference_weights: dict[str, float] | None = None
    state_machine: dict = field(default_factory=dict)
    source: str = ""
    raw: dict = field(default_factory=dict)

    @property
    def object_names(self) -> list[str]:
        return list(self.scenarios[0].regions)

    def scenario(self, name: str) -> Scenario:
        return next(s for s in self.scenarios if s.name == name)


# ---- Parsing ------------------------------------------------------------------------------------


def _pair(value, what: str, errors: list[str]) -> tuple[float, float] | None:
    if not isinstance(value, (list, tuple)) or len(value) != 2 or not all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value):
        errors.append(f"{what} must be a list of two numbers, got {value!r}")
        return None
    lo, hi = float(value[0]), float(value[1])
    if not (math.isfinite(lo) and math.isfinite(hi)):
        errors.append(f"{what} must be finite, got {value!r}")
        return None
    return lo, hi


def _range(value, what: str, errors: list[str], allow_equal: bool = False) -> tuple[float, float] | None:
    pair = _pair(value, what, errors)
    if pair is None:
        return None
    lo, hi = pair
    if lo > hi or (lo == hi and not allow_equal):
        errors.append(f"{what} must have min < max, got {list(value)}")
        return None
    return pair


def parse_profile(data: dict, source: str = "") -> CollectionProfile:
    """Validate ``data`` (a loaded profile) and return it as a :class:`CollectionProfile`."""
    errors: list[str] = []
    if not isinstance(data, dict):
        raise ProfileError(["the profile must be a JSON object"], source)

    known_top = {"profile_version", "name", "task", "description", "objects", "light", "reference_weights", "state_machine"}
    unknown = sorted(k for k in data if k not in known_top and not k.startswith("_"))
    if unknown:
        errors.append(f"unknown top-level keys {unknown} (keys starting with '_' are comments)")

    version = data.get("profile_version", PROFILE_VERSION)
    if version != PROFILE_VERSION:
        errors.append(f"profile_version {version!r} is not supported (expected {PROFILE_VERSION})")

    name = data.get("name")
    if not isinstance(name, str) or not _NAME_RE.match(name):
        errors.append(f"name must be a non-empty string of letters, digits, '_', '-', '.', got {name!r}")
        name = "invalid"

    task = data.get("task")
    if task is not None and not isinstance(task, str):
        errors.append(f"task must be a string, got {task!r}")

    objects = data.get("objects")
    scenarios: list[Scenario] = []
    min_distance, max_retries, center_offsets = 0.0, 0, {}
    if not isinstance(objects, dict):
        errors.append("objects must be an object with 'scenarios'")
    else:
        unknown = sorted(k for k in objects if k not in {"min_center_distance", "max_retries", "center_offsets", "scenarios"} and not k.startswith("_"))
        if unknown:
            errors.append(f"unknown keys in objects: {unknown}")
        min_distance = objects.get("min_center_distance", 0.0)
        if not isinstance(min_distance, (int, float)) or isinstance(min_distance, bool) or min_distance < 0:
            errors.append(f"objects.min_center_distance must be a number >= 0, got {min_distance!r}")
            min_distance = 0.0
        max_retries = objects.get("max_retries", 100)
        if not isinstance(max_retries, int) or isinstance(max_retries, bool) or max_retries < 0:
            errors.append(f"objects.max_retries must be a whole number >= 0, got {max_retries!r}")
            max_retries = 0

        raw_offsets = objects.get("center_offsets", {})
        if not isinstance(raw_offsets, dict):
            errors.append("objects.center_offsets must map object names to [dx, dy]")
            raw_offsets = {}
        for obj, offset in raw_offsets.items():
            pair = _pair(offset, f"objects.center_offsets.{obj}", errors)
            if pair is not None:
                center_offsets[obj] = pair

        raw_scenarios = objects.get("scenarios")
        if not isinstance(raw_scenarios, list) or not raw_scenarios:
            errors.append("objects.scenarios must be a non-empty list")
            raw_scenarios = []
        seen: set[str] = set()
        object_set: set[str] | None = None
        for index, raw in enumerate(raw_scenarios):
            where = f"objects.scenarios[{index}]"
            if not isinstance(raw, dict):
                errors.append(f"{where} must be an object")
                continue
            unknown = sorted(k for k in raw if k not in {"name", "weight", "regions"} and not k.startswith("_"))
            if unknown:
                errors.append(f"unknown keys in {where}: {unknown}")
            s_name = raw.get("name", f"scenario_{index}")
            if not isinstance(s_name, str) or not _NAME_RE.match(s_name):
                errors.append(f"{where}.name must be a string of letters, digits, '_', '-', '.', got {s_name!r}")
                s_name = f"scenario_{index}"
            if s_name in seen:
                errors.append(f"{where}.name '{s_name}' is used twice")
            seen.add(s_name)
            weight = raw.get("weight", 1.0)
            if not isinstance(weight, (int, float)) or isinstance(weight, bool) or not weight > 0:
                errors.append(f"{where}.weight must be a number > 0, got {weight!r}")
                weight = 1.0
            raw_regions = raw.get("regions")
            if not isinstance(raw_regions, dict) or not raw_regions:
                errors.append(f"{where}.regions must map every object to {{'x': [min, max], 'y': [min, max]}}")
                continue
            regions: dict[str, Region] = {}
            for obj, region in raw_regions.items():
                if not isinstance(region, dict) or set(region) - {"x", "y"} or not {"x", "y"} <= set(region):
                    errors.append(f"{where}.regions.{obj} must be {{'x': [min, max], 'y': [min, max]}}, got {region!r}")
                    continue
                rx = _range(region["x"], f"{where}.regions.{obj}.x", errors, allow_equal=True)
                ry = _range(region["y"], f"{where}.regions.{obj}.y", errors, allow_equal=True)
                if rx is not None and ry is not None:
                    regions[obj] = Region(rx, ry)
            if object_set is None:
                object_set = set(raw_regions)
            elif set(raw_regions) != object_set:
                errors.append(f"{where}.regions lists {sorted(raw_regions)}; every scenario must list the same objects {sorted(object_set)}")
            scenarios.append(Scenario(s_name, float(weight), regions))
        unknown_offsets = sorted(set(center_offsets) - (object_set or set()))
        if unknown_offsets and object_set:
            errors.append(f"objects.center_offsets names objects without a region: {unknown_offsets}")

    light = data.get("light")
    if light is not None:
        if not isinstance(light, dict):
            errors.append("light must be an object")
            light = None
        else:
            unknown = sorted(k for k in light if k not in {"name", "intensity_range", "color_temperature_range"} and not k.startswith("_"))
            if unknown:
                errors.append(f"unknown keys in light: {unknown}")
            parsed = {"name": light.get("name", "rect_light")}
            if not isinstance(parsed["name"], str):
                errors.append(f"light.name must be a string, got {parsed['name']!r}")
            for key in ("intensity_range", "color_temperature_range"):
                if key in light:
                    pair = _range(light[key], f"light.{key}", errors, allow_equal=True)
                    if pair is not None and pair[0] <= 0:
                        errors.append(f"light.{key} must be positive, got {list(light[key])}")
                    parsed[key] = pair
            light = parsed

    weights = data.get("reference_weights")
    if weights is not None:
        if (
            not isinstance(weights, dict)
            or not weights
            or not all(isinstance(k, str) and isinstance(v, (int, float)) and not isinstance(v, bool) and v >= 0 for k, v in weights.items())
            or sum(weights.values()) <= 0
        ):
            errors.append(f"reference_weights must map forms to numbers >= 0 with a positive sum, got {weights!r}")
            weights = None
        else:
            weights = {k: float(v) for k, v in weights.items()}

    sm_options = data.get("state_machine", {})
    if not isinstance(sm_options, dict):
        errors.append("state_machine must be an object")
        sm_options = {}
    for key, value in sm_options.items():
        if key.startswith("_"):
            continue
        expected = KNOWN_STATE_MACHINE_OPTIONS.get(key)
        if expected is None:
            errors.append(f"unknown state_machine option '{key}' (known: {sorted(KNOWN_STATE_MACHINE_OPTIONS)})")
        elif expected is float:
            low, high = _STATE_MACHINE_OPTION_RANGES[key]
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                errors.append(f"state_machine.{key} must be a number, got {value!r}")
            elif not low <= value <= high:
                errors.append(f"state_machine.{key} must be in [{low}, {high}], got {value!r}")
        elif not isinstance(value, expected):
            errors.append(f"state_machine.{key} must be {expected.__name__}, got {value!r}")
    if "perturbation_prob" in sm_options and "perturbation_cm" not in sm_options:
        errors.append("state_machine.perturbation_prob has no effect without state_machine.perturbation_cm")
    sm_options = {
        k: float(v) if KNOWN_STATE_MACHINE_OPTIONS.get(k) is float and isinstance(v, (int, float)) else v
        for k, v in sm_options.items()
        if not k.startswith("_")
    }

    if errors:
        raise ProfileError(errors, source)
    return CollectionProfile(
        name=name,
        scenarios=scenarios,
        min_center_distance=float(min_distance),
        max_retries=int(max_retries),
        center_offsets=center_offsets,
        task=task,
        description=str(data.get("description", "")),
        light=light,
        reference_weights=weights,
        state_machine=sm_options,
        source=source,
        raw=data,
    )


def load_profile(path: str | Path) -> CollectionProfile:
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ProfileError([f"file not found: {path}"], str(path)) from None
    except json.JSONDecodeError as exc:
        raise ProfileError([f"not valid JSON: {exc}"], str(path)) from None
    return parse_profile(data, source=str(path))


# ---- Sampling -----------------------------------------------------------------------------------


def _centers(layout: dict[str, tuple[float, float]], offsets: dict[str, tuple[float, float]]) -> dict[str, tuple[float, float]]:
    return {n: (x + offsets.get(n, (0.0, 0.0))[0], y + offsets.get(n, (0.0, 0.0))[1]) for n, (x, y) in layout.items()}


def min_pair_distance(layout: dict[str, tuple[float, float]], offsets: dict[str, tuple[float, float]]) -> float:
    """Smallest xy distance between the centres of two objects of ``layout`` (inf for fewer than two)."""
    centers = list(_centers(layout, offsets).values())
    best = math.inf
    for i in range(len(centers)):
        for j in range(i + 1, len(centers)):
            best = min(best, math.dist(centers[i], centers[j]))
    return best


def choose_scenario(rng: random.Random, profile: CollectionProfile) -> Scenario:
    return rng.choices(profile.scenarios, weights=[s.weight for s in profile.scenarios])[0]


def sample_layout(
    rng: random.Random, profile: CollectionProfile, scenario: Scenario | None = None
) -> tuple[str, dict[str, tuple[float, float]], bool]:
    """Draw one episode's object root positions: (scenario name, {object: (x, y)}, separated).

    ``separated`` is False when every one of the ``max_retries + 1`` draws had two objects closer
    than ``min_center_distance``; the last draw is returned then.
    """
    scenario = scenario or choose_scenario(rng, profile)
    layout: dict[str, tuple[float, float]] = {}
    for _ in range(profile.max_retries + 1):
        layout = {n: (rng.uniform(*r.x), rng.uniform(*r.y)) for n, r in scenario.regions.items()}
        if min_pair_distance(layout, profile.center_offsets) >= profile.min_center_distance:
            return scenario.name, layout, True
    return scenario.name, layout, False


def spawn_layout(profile: CollectionProfile, seed: int = 0) -> dict[str, tuple[float, float]]:
    """A separated layout used as the objects' ``init_state`` (where they appear before the first reset)."""
    rng = random.Random(f"{seed}:spawn")
    for scenario in profile.scenarios:
        for _ in range(1000):
            _, layout, ok = sample_layout(rng, profile, scenario)
            if ok:
                return layout
    raise ProfileError(["no scenario yields a layout with the objects min_center_distance apart; widen the regions"], profile.source)


def profile_stats(profile: CollectionProfile, samples: int = 4000, seed: int = 0) -> dict:
    """Monte-Carlo summary: scenario shares, share of layouts that needed the fallback, mean retries."""
    rng = random.Random(seed)
    counts = {s.name: 0 for s in profile.scenarios}
    failed = {s.name: 0 for s in profile.scenarios}
    for _ in range(samples):
        name, _, ok = sample_layout(rng, profile)
        counts[name] += 1
        failed[name] += 0 if ok else 1
    # Acceptance probability of a single draw per scenario (how often a redraw is needed).
    accept = {}
    for scenario in profile.scenarios:
        hits = 0
        for _ in range(2000):
            layout = {n: (rng.uniform(*r.x), rng.uniform(*r.y)) for n, r in scenario.regions.items()}
            hits += min_pair_distance(layout, profile.center_offsets) >= profile.min_center_distance
        accept[scenario.name] = hits / 2000
    return {"samples": samples, "scenario_share": {k: v / samples for k, v in counts.items()}, "unseparated": failed, "single_draw_acceptance": accept}


# ---- Applying to an Isaac Lab task configuration -------------------------------------------------


def _event_terms(env_cfg):
    events = env_cfg.events
    items = events.items() if isinstance(events, dict) else vars(events).items()
    return [(name, term) for name, term in items if hasattr(term, "func") and hasattr(term, "params")]


def _func_name(term) -> str:
    return getattr(term.func, "__name__", type(term.func).__name__)


def apply_profile(env_cfg, profile: CollectionProfile, task_id: str | None = None) -> dict:
    """Apply ``profile`` to ``env_cfg`` (before ``gym.make``) and return a summary for the logs.

    * Object start positions: the task's object-position reset event (``reset_objects_apart`` or
      Isaac Lab's ``reset_root_state_uniform``) is replaced, under the same event name so the event
      order stays the same, by ``simulator.datagen.profile_events.reset_objects_from_profile``. Each
      object's ``init_state`` x, y is set to a separated layout of the profile (the spawn before the
      first reset); z and the rotation stay as configured.
    * Light: the ranges of the ``randomize_light`` event of the named light.
    * Task wording: ``reference_weights`` of the configuration and of its reference-form event.
    * State machine: ``env_cfg.state_machine_options`` (read by the state machine in ``setup``).
    """
    from simulator.datagen.profile_events import profile_reset_term

    errors: list[str] = []
    if profile.task and task_id and profile.task != task_id:
        errors.append(f"profile is for task {profile.task}, not {task_id}")

    tracked = list(getattr(env_cfg, "tracked_object_names", []) or [])
    names = profile.object_names
    if tracked and set(names) != set(tracked):
        errors.append(f"profile regions list {sorted(names)}; the task tracks {sorted(tracked)} (list exactly these)")
    for name in names:
        if not hasattr(env_cfg.scene, name):
            errors.append(f"the scene has no object '{name}'")

    terms = _event_terms(env_cfg)
    pose_terms = [
        (n, t)
        for n, t in terms
        if _func_name(t) in ("reset_objects_apart", "reset_root_state_uniform")
        and (set(t.params.get("pose_ranges", {})) & set(names) or getattr(t.params.get("asset_cfg"), "name", None) in names)
    ]
    if not pose_terms:
        errors.append("the task configuration has no object-position reset event (reset_objects_apart) to replace")

    light_term = None
    if profile.light is not None:
        light_name = profile.light["name"]
        light_term = next(
            (t for _, t in terms if _func_name(t) == "randomize_light" and getattr(t.params.get("asset_cfg"), "name", None) == light_name),
            None,
        )
        if light_term is None:
            errors.append(f"the task configuration has no randomize_light event for '{light_name}'")

    reference_term = None
    if profile.reference_weights is not None:
        reference_term = next((t for _, t in terms if _func_name(t) == "choose_object_references"), None)
        if reference_term is None:
            errors.append("the task configuration has no choose_object_references event (reference_weights cannot be applied)")
        refs = getattr(env_cfg, "object_references", {}) or {}
        for form, weight in profile.reference_weights.items():
            missing = [obj for obj, phrases in refs.items() if form not in phrases]
            if weight > 0 and missing:
                errors.append(f"reference form '{form}' has no phrase for {missing} in the task's object_references")

    if errors:
        raise ProfileError(errors, profile.source)

    # Objects: replace the first position event, drop any other one that moves the same objects.
    spawn = spawn_layout(profile)
    for name, (x, y) in spawn.items():
        init = getattr(env_cfg.scene, name).init_state
        init.pos = (float(x), float(y), float(init.pos[2]))
    first_name = pose_terms[0][0]
    events = env_cfg.events
    new_term = profile_reset_term(profile.raw)
    if isinstance(events, dict):
        events[first_name] = new_term
    else:
        setattr(events, first_name, new_term)
    for extra_name, _ in pose_terms[1:]:
        if isinstance(events, dict):
            events[extra_name] = None
        else:
            setattr(events, extra_name, None)

    summary: dict = {
        "profile": profile.name,
        "source": profile.source,
        "scenarios": {s.name: {"weight": s.weight, "regions": {n: {"x": list(r.x), "y": list(r.y)} for n, r in s.regions.items()}} for s in profile.scenarios},
        "min_center_distance": profile.min_center_distance,
        "replaced_event": first_name,
    }

    if light_term is not None:
        for key in ("intensity_range", "color_temperature_range"):
            if profile.light.get(key) is not None:
                light_term.params[key] = tuple(profile.light[key])
        summary["light"] = {k: list(v) if isinstance(v, tuple) else v for k, v in profile.light.items()}

    if reference_term is not None:
        weights = dict(profile.reference_weights)
        env_cfg.reference_weights = weights
        reference_term.params["weights"] = weights
        if getattr(env_cfg, "task_description_template", "") and hasattr(env_cfg, "reference_text"):
            env_cfg.task_description = env_cfg.reference_text(max(weights, key=weights.get))
        summary["reference_weights"] = weights

    env_cfg.state_machine_options = dict(profile.state_machine)
    env_cfg.collection_profile_name = profile.name
    summary["state_machine"] = dict(profile.state_machine)
    return summary


# ---- Command line: check a profile without the simulator ----------------------------------------


def _main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Check a collection profile and print what it samples (no simulator needed).")
    parser.add_argument("profiles", nargs="+", type=Path)
    parser.add_argument("--samples", type=int, default=4000)
    args = parser.parse_args(argv)
    status = 0
    for path in args.profiles:
        try:
            profile = load_profile(path)
        except ProfileError as exc:
            print(exc)
            status = 1
            continue
        stats = profile_stats(profile, args.samples)
        print(f"{path}: profile '{profile.name}' OK ({len(profile.scenarios)} scenario(s), objects {profile.object_names})")
        for scenario in profile.scenarios:
            share = stats["scenario_share"][scenario.name]
            accept = stats["single_draw_acceptance"][scenario.name]
            print(f"  scenario {scenario.name:<16} weight {scenario.weight:<5g} share {share:6.1%}  single-draw acceptance {accept:6.1%}  unseparated {stats['unseparated'][scenario.name]}")
            for obj, region in scenario.regions.items():
                print(f"    {obj:<12} x {region.x[0]:.3f}..{region.x[1]:.3f}  y {region.y[0]:.3f}..{region.y[1]:.3f}")
        if profile.light:
            print(f"  light {profile.light}")
        if profile.reference_weights:
            print(f"  reference_weights {profile.reference_weights}")
        if profile.state_machine:
            print(f"  state_machine {profile.state_machine}")
    return status


if __name__ == "__main__":
    raise SystemExit(_main())
