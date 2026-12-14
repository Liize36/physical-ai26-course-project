"""Reset event of a collection profile: place the objects of each episode as the profile says.

Installed by :func:`simulator.datagen.collection_profile.apply_profile` in place of the task's own
object-position event. Used for recording only; rollout builds its environment from ``eval/`` and
never sees it.

Per reset and env: draw a scenario of the profile, draw every object's root (x, y) inside the
scenario's region for it, redraw while two object centres are closer than ``min_center_distance``,
then write the poses (z and rotation from the object's ``init_state``, zero velocity). The draws come
from a private RNG seeded with ``env.cfg.seed`` and the profile name, so a session is reproducible
from its seed and two sessions with different seeds give different layouts.

The drawn scenario of each env is kept in ``env.collection_scenarios[env_id]`` (for the attempt log
of ``scripts/datagen/generate.py``); ``env.collection_unseparated_layouts`` counts layouts that kept
two objects too close after every retry.
"""

from __future__ import annotations

import random

import torch
from isaaclab.managers import EventTermCfg, ManagerTermBase

from simulator.datagen.collection_profile import parse_profile, sample_layout


class reset_objects_from_profile(ManagerTermBase):
    def __init__(self, cfg: EventTermCfg, env) -> None:
        super().__init__(cfg, env)
        self._profile = parse_profile(cfg.params["profile"], source="event params")
        seed = env.cfg.seed if env.cfg.seed is not None else 0
        self._rng = random.Random(f"{seed}:collection_profile:{self._profile.name}")
        env.collection_scenarios = [""] * env.num_envs
        env.collection_unseparated_layouts = 0

    def __call__(self, env, env_ids: torch.Tensor | None, profile: dict) -> None:
        ids = list(range(env.num_envs)) if env_ids is None else sorted(int(i) for i in env_ids.tolist())
        if not ids:
            return
        names = self._profile.object_names
        xy = {name: [] for name in names}
        for env_id in ids:
            scenario, layout, separated = sample_layout(self._rng, self._profile)
            env.collection_scenarios[env_id] = scenario
            if not separated:
                env.collection_unseparated_layouts += 1
                print(f"[collection profile] env {env_id}: no separated layout after {self._profile.max_retries} retries in scenario '{scenario}'; using the last draw")
            for name in names:
                xy[name].append(layout[name])

        id_tensor = torch.tensor(ids, device=env.device, dtype=torch.long)
        for name in names:
            asset = env.scene[name]
            root = asset.data.default_root_state[id_tensor].clone()
            positions = root[:, 0:3].clone()
            positions[:, 0:2] = torch.tensor(xy[name], device=env.device, dtype=positions.dtype)
            positions += env.scene.env_origins[id_tensor]
            asset.write_root_pose_to_sim(torch.cat([positions, root[:, 3:7]], dim=-1), env_ids=id_tensor)
            asset.write_root_velocity_to_sim(torch.zeros_like(root[:, 7:13]), env_ids=id_tensor)


def profile_reset_term(profile_data: dict) -> EventTermCfg:
    """The reset event for the (raw, JSON) profile ``profile_data``."""
    return EventTermCfg(func=reset_objects_from_profile, mode="reset", params={"profile": profile_data})
