# Toy Blocks Collection: data collection design

Task: `HCIS-ToyBlocksCollection-SingleArm-v0` (entry level). A Franka Panda puts three blocks (green
bridge, blue cylinder, red triangle) into a storage box. Demonstrations are generated with the
scripted state machine in Isaac Sim and recorded as a LeRobot v3 dataset (60 fps, `front` and
`wrist` cameras at 640×480). This document explains what we collect and why. The step-by-step
procedure is in [glowsai_toy_blocks_guide_zh.md](glowsai_toy_blocks_guide_zh.md) (Traditional Chinese).

## 1. What the evaluation asks for

The public evaluation file (`eval/toy_blocks_collection_eval.py`) defines the test distribution:

| Factor | Public evaluation |
|---|---|
| Block start positions (root, env-local) | green (3.45, 0.82), blue (3.33, 0.82), red (3.39, 0.72), each ±3 cm; roots ≥ 8 cm apart |
| Light (`rect_light`) | intensity 2500–8000, color temperature 3000–6500 K |
| Task wording | blocks named by name ("bridge", "cylinder", "triangle") or by color ("green object", ...), 50/50 |
| Success | every block root inside the box, in the box frame: x ∈ (−0.1425, 0.1332), y ∈ (−0.0959, 0.0932), z ∈ (0, 0.11) |
| Episode limit | 60 s |

The private test uses block positions other than the public file's, so a policy that only
covers the public layout is not enough.

## 2. Problems in the shipped recording setup

The recording configuration that ships with the task does not match the evaluation:

| Factor | Shipped recording config | Consequence |
|---|---|---|
| Positions | green (3.25, 0.95), blue (3.40, 0.80), red (3.50, 0.90), each ±5 cm | The green and red ranges do not overlap the evaluation's ranges at all: the policy would never see the evaluation layout. |
| Light | 4500–5500, 5300–5900 K | Covers about 3% of the evaluation's intensity × temperature range. |
| Wording | name 99% / color 1% | The color wording, half of the evaluation, is almost absent. |

Three problems in the data generator itself:

1. **Success check.** The state machine accepted a block within ±12 cm (x, y) and ±8 cm (z) of
   the box root, in the world frame. That region extends past the box walls, so the dataset could
   contain "successful" episodes that the evaluator counts as failures. The check now uses the
   evaluator's box-frame test with a 5 mm safety margin: every recorded episode is a success
   under the evaluator's criterion.
2. **Fall detection.** The generator aborted an attempt when a block's world z dropped below 0.
   The table top is at z ≈ 0.36, so a block that fell off the table was never detected. Failure
   is now detected early: a block below z = 0.25 (off the table), or a block placed in an
   earlier phase that is no longer in the box. When every parallel environment has failed, the
   round ends at once instead of running its remaining phases.
3. **Block separation.** The task resamples layouts whose block *roots* are closer than 8 cm.
   The cylinder's root is at one end of its 7.2 cm axis, so two roots 8 cm apart can still
   overlap. We measured each block's geometric centre relative to its root from the USD assets
   (green (−0.006, +0.016), blue (−0.036, 0), red (+0.011, 0) m) and separate the *centres* by 8 cm.
   This excludes only 0.03% of the layouts the evaluation can produce (Monte-Carlo, 20,000
   evaluation layouts), so the evaluation distribution stays inside ours.

## 3. Collection design

Collection settings live in *collection profiles* (`collection_profiles/toy_blocks/*.json`).
`scripts/datagen/generate.py --collection_profile <file>` applies one to the task configuration
at run time, so the task and evaluation files stay unchanged (a course test pins the shipped
recording configuration).

### 3.1 Block positions: a mixture of two scenarios

Each episode draws one scenario, then places each block uniformly in that scenario's region and
redraws until the centres are 8 cm apart.

| Scenario | Weight | Regions (root x, y in m) | Purpose |
|---|---|---|---|
| `eval_dense` | 50% | evaluation nominal ±6 cm: green x 3.39–3.51, y 0.76–0.88; blue x 3.27–3.39, y 0.76–0.88; red x 3.33–3.45, y 0.66–0.78 | Dense coverage of the public evaluation layout and its neighbourhood (twice the evaluation's ±3 cm) |
| `broad` | 50% | green x 3.20–3.55, y 0.66–0.98; blue x 3.25–3.55, y 0.66–1.00; red x 3.20–3.52, y 0.66–1.00 | Any arrangement in the reachable table area in front of the box, for the private test |

A single draw is accepted 78% (`eval_dense`) and 62% (`broad`) of the time, so the redraw is cheap,
and no layout failed to separate in 4,000 samples. The broad regions stay clear of the box
(x 2.90–3.11) and within the arm's reach from its base at (3.30, 0.35).

### 3.2 Light

Intensity 2000–9000 and 2700–7000 K, slightly wider than the evaluation (2500–8000, 3000–6500 K),
so the edges of the evaluation range are not extrapolation. About 64% of episodes fall inside the
evaluation's ranges.

### 3.3 Wording

Name and color wording 50/50, as in the evaluation. Language-conditioned policies (pi0, SmolVLA,
GR00T) need both forms; Diffusion Policy and ACT ignore the text.

### 3.4 Fewer standing-still frames (optional)

The state machine runs fixed-length phases (250, 100, 30, 100, 250, 50, 30 steps per block, 40.5 s
per episode). When a phase's motion finishes early the arm stands still for the rest of the phase,
and those frames teach a policy to pause: the same observation is labelled "wait" early in the pause
and "go" at its end. The longest pause is the hover above the second and third block. The hand
reaches its target within about a second (estimated; `idle.png` of the report shows the actual
share), then waits out the remaining 250 steps. A policy trained on such pauses can stop above a block
and never descend.

The profile option `adaptive_phases` ends the following phases early:

- the hover, for the second and third block only;
- the approach;
- the move above the box;
- the lowering.

A phase ends once the hand is within 1 cm and 0.1 rad of its target pose, moving slower than
3 cm/s, for 5 consecutive steps. This must hold in every parallel environment, since they run in
lockstep, and a phase never ends before 15 steps.

The first block's hover is a timed interpolation from the start pose and has no pause. Grasp, lift
and release keep their fixed durations. The fixed durations remain the upper bound.
`v1_mix_adaptive.json` is `v1_mix` with this option. We use it only if a pilot shows the same
success rate as the fixed phases.

### 3.5 Recovery demonstrations (optional)

A scripted demonstration never leaves its ideal path, so the dataset has no example of what to do
one centimetre off it. A learned policy makes small errors. Each error leads to a state the data does
not contain, and the errors grow (compounding error). In this task an error of 1–2 cm above a block is
enough to miss the grasp.

The profile options `perturbation_cm` and `perturbation_prob` add pushes:

- **Where.** The four travel phases: hover, approach, move above box, and lower.
- **How often.** With probability `perturbation_prob` per phase.
- **What happens.** The executed action aims at the target plus an offset that rises and falls
  over 0.5–1 s, as a half sine.
- **Offset size.** Sideways, 0.5–1 × `perturbation_cm` in a random direction for each
  environment. Upward, up to 0.5 × `perturbation_cm`; never downward.

The dataset records the state machine's action toward the true target, not the pushed action. The
policy therefore sees the hand off its path together with the action that brings it back. This is
DART (Laskey et al., CoRL 2017): noise is injected into the demonstrator's execution, and the
demonstrator's own actions are the labels. `generate.py` passes these actions to the LeRobot recorder
(`set_action_labels`), and it refuses to record pushes with any other recorder.

A push starts in the first 20 steps of a phase and ends at least 5 steps before the phase's fixed
duration, so it never reaches into the grasp or the release. Adaptive phases do not end during a push.

`v1_mix_perturb.json` is `v1_mix_adaptive` with pushes of up to 1.5 cm in half of the travel phases.
About 6 pushes of 0.5–1 s fall on each episode, so most frames remain unpushed.

**Cost and evidence.**

- Pushes can make a grasp fail. Failed attempts are not recorded, so the cost is collection time,
  which the pilot measures.
- Whether pushes help the policy is measured, not assumed: policies trained on the same number of
  episodes with and without pushes, evaluated on the same rollout. This is a before-and-after
  comparison for the report.

### 3.6 Grasp retries (second round, from evaluation feedback)

**The feedback.** Rollouts of a GR00T N1.5 policy trained on `toyblocks-v1` (one epoch, 50 episodes
on the public evaluation, seed 42) showed that a missed grasp ends the attempt. In all 23 episodes
where the green block was not lifted, the gripper touched the block and nudged it 1.7–4.4 cm, but
the policy never grasped again. Every successful grasp happened 5.7–11.5 s into the episode, and
successful episodes finished in 36–44 s, leaving at least 16 s for a second try. The cause on the
data side: `toyblocks-v1` keeps only attempts whose three grasps all succeeded at the first try, and
its pushes (§3.5) end before the grasp. The data never shows a closed, empty gripper next to a block,
so the policy has no example of what to do after a miss.

**The design.** The profile option `retry_prob` adds demonstrations of a missed grasp and its
correction:

- **Which rounds and blocks.** In a share `retry_prob` of the rounds, one block, chosen at random,
  gets a deliberately missed first grasp. All environments of a round run in lockstep (§3.4), so they
  share the block and the timing; the size of the miss is drawn per environment.
- **The miss.** The executed approach and close go down to the normal grasp height, but beside the
  block, across the fingers' closing direction: the fingers come down next to the block and may brush
  and nudge it, as in the rollouts. The offset from the grasp point is 3–4 cm for green, 7–7.8 cm for
  blue and 4.8–6 cm for red, always toward the side where the block reaches less far from the grasp
  point. The side is defined in the block's own frame, so it turns with the block. The sizes come from
  the block meshes at their simulated poses in the hand frame (a finger clears green from 2 cm, blue
  from 5.4 cm and red from 4.2 cm on; the hand can stop up to 1 cm short, and with 6–7 cm for blue a
  finger touched the cylinder's end in 7 of 32 logged misses and set it rolling, sometimes off the table,
  which ends the round for every environment). A miss that closes in the air above the block was considered
  and dropped, because policies do not fail that way.
- **Trade-off: one fixed side per block.** The data shows each block missed on one side only. Missing
  on the long side as well would need offsets of about 6–8 cm, close to the smallest distance between
  two blocks (8 cm), so the fingers could hit or grasp a neighbour. The correction itself (open, back
  off, re-aim, grasp) does not depend on the side.
- **Noticing it.** 30 steps (0.5 s) into the lift, the block has not risen more than 1.5 cm and the
  fingers have closed to less than 1 cm apart.
- **The correction.** The arm opens the gripper and backs off until the hand is 20 cm above the block's
  current position (fingertips, 11.3 cm below the hand frame, at least 5 cm above the block's top, so
  that re-aiming does not push the block), re-aiming at its current yaw. The back-off ends as soon as the hand is there and at rest
  (at most 90 steps). The normal approach, grasp and lift of the same block follow, then the rest of
  the episode. This second approach ends as soon as the hand stops going down in every environment
  (at most 100 steps): it starts 10 cm lower than a first approach, and with the full duration the hand
  kept pressing on the table, slid sideways and pushed the red block by up to 4.7 cm.
- **Labels.** The dataset records, in every state, what an attentive demonstrator would do, not the
  scripted miss (the same mechanism as the pushes, §3.5). During the missed approach and close: move
  toward the true grasp with the gripper kept open. Recording the scripted close there would teach the
  very failure seen in the rollouts, closing while misaligned. From the start of the lift, when the
  fingers have closed on nothing: open and back off. The executed lift lasts until the check, so the
  states show the empty fingers and the block left behind; the labels already show the reaction. What
  the dataset shows is thus a hand off target being corrected, an empty close being undone, and the
  second grasp.
- **What is recorded.** Success is unchanged: all three blocks in the box. An environment whose
  planned miss grasped the block after all shows no retry; it is not recorded.
- **Time.** One retry adds about 4 s to a 41 s demonstration; there is at most one per episode, so the
  demonstration stays well inside the 60 s evaluation episode.

`v2_retry.json` is `v1_mix_perturb` (the profile of `toyblocks-v1`) with `retry_prob` 1.0: every round plans one miss, so almost every
recorded episode shows a retry; the first-try grasps come from `toyblocks-v1`. Positions,
light, wording, pushes and the demonstration style are unchanged, so the two datasets can be trained
on together: `toyblocks-v1` provides first-try grasps, `toyblocks-v2-retry` retries. `toyblocks-v2-retry` is not
meant to be trained on alone: without v1 a policy would only have seen a first grasp that misses. The
attempt log records, per attempt, the block, whether the miss missed, the block's rise and
the finger gap at the check (`retry_*` fields); `attempt_stats.py` summarises them.

**What the first pilot changed.** The first version (seed 22, 40 attempts) missed 3–4.5 cm to a random
side or 6–9 cm above the block, and backed off to a hand height of 10 cm. Only 15 of 40 planned misses
missed (blue 0 of 16), and none of the red retries succeeded: the hand frame is 11.3 cm above the
fingertips, so the raised misses still grasped blue and red every time, and the back-off left the fingertips on the
table, where re-aiming pushed the block away. The offsets and the back-off height above were set from
logged hand and block poses.

**Why not retry after natural failures.** The environments of a round share one timeline. A retry
triggered by one environment's failed grasp would make every other environment open its gripper and
drop the block it holds. Planned misses keep all environments on the same timeline.

**Evidence.** Policies trained on `toyblocks-v1` alone and on `toyblocks-v1` plus
`toyblocks-v2-retry`, evaluated on the same rollout: the success rate, and how often a policy grasps
again after a miss (counted from the rollout videos or the block trajectories).

## 4. Measuring and verifying the data

- **Attempt log.** `--attempt_log` writes one JSON line per attempt, successful or not, with its
  start positions, light, wording, scenario, outcome and the state-machine phase where it stopped.
  The dataset keeps successful episodes only, so this log is the only record of where the state
  machine fails. `scripts/toy_blocks/attempt_stats.py` turns it into success rates per scenario,
  failure locations and successful episodes per hour.
- **Specs** (`my_specs/toy_blocks/`, checked by `scripts/store.py verify`):

  | Spec | Area | Grid | Minimum | Expected at 300 episodes |
  |---|---|---|---|---|
  | `object_pose.ttl` | evaluation nominal ±6 cm | 4×4 (3 cm cells) | 3 per cell | ≈ 10 per cell |
  | `object_pose_broad.ttl` | the broad regions | 5×5 (6–7 cm cells) | 2 per cell | ≈ 6 per cell, more near the centre |
  | `image_augmentation.ttl` | evaluation light ranges | 3×3 | 8 per cell | ≈ 21 per cell |
  | `object_property.ttl` | each of the 6 phrases | | 30 episodes | ≈ 150 |

  The expectations assume a success rate that does not depend on position, and they ignore the
  slight thinning of crowded areas caused by the separation rule. A few broad cells may still
  fall short; those are the cells that the gap-filling step targets.
- **Dataset report.** `scripts/toy_blocks/dataset_report.py` plots start positions against the
  evaluation and spec areas, the light distribution, standing-still frames per episode, success
  and failure by start position, and first and last camera frames. It counts cells with the
  verifier's own lattice code. When cells are short, it writes `fill_profile.json`: one scenario
  per short cell (that block in the cell, the others in the broad regions, weight = missing
  episodes), which the next session records with.

## 5. Is the data good enough to train on?

Three questions, answered at different times:

| Question | How it is answered | Nature |
|---|---|---|
| Can the team train on it? | `scripts/toy_blocks/check_trainable.py --train-steps 50`. It loads the dataset with `LeRobotDataset`, as `lerobot-train` does, and asserts that the policy inputs are exactly `observation.state` (9) and the `front` and `wrist` cameras (480×640), the inputs `scripts/rollout.py` provides. It also checks that normalization statistics exist and that sampled frames decode with a 16-step action chunk, then runs a short `lerobot-train`. Visual inspection with the LeRobot visualizer completes it. | Pass or fail; required before every upload |
| Does it cover the conditions the evaluation tests? | The specs (section 4) | Necessary, not sufficient: coverage raises the chance of generalization, it does not guarantee it |
| Is there enough of it? | A data-scaling curve: the same policy trained on 1/3, 2/3 and all episodes (`--dataset.episodes`) and evaluated on the same rollout. If success still rises from 2/3 to all, more data helps, best in the regions where `store.py compare` locates failures. If it is flat, the bottleneck is the policy or the data quality, not the amount. | Only measurable with training and rollout |

Why the spec values are what they are:

- **Areas.** `object_pose.ttl` covers the public evaluation's ±3 cm square with a margin
  (±6 cm). The evaluation's edge positions then lie inside the data, not on its border, where
  learned policies extrapolate poorly. `object_pose_broad.ttl` covers the area the private test
  may use. It is limited to the reachable part of the table in front of the box, because
  unreachable corners would only waste collection time (course guidance, `docs/object_pose.md` §3.2).
- **Cell size.** The course guidance is "how far the object can move before the grasp has to
  change". The blocks are 4–7 cm, so 3 cm cells near the evaluation layout resolve finer than
  one block size. The broad spec uses 6–7 cm cells (about one block size): there it checks for
  blind spots, not density.
- **Minimum per cell.** 1 would only prove that one example exists. 3 (near the evaluation) and 2
  (broad) require repeated examples in every neighbourhood. The values also sit well below the
  expected counts at 300 episodes (≈10 and ≈6 per cell), so a failing cell flags a real hole in
  the random sampling, not a budget that is too small.
- **Light.** 3 bins per axis separate dark, medium and bright, and warm, neutral and cool light:
  the changes that alter the whole image. 8 per cell is about a third of the expected 21.
- **Wording.** 30 episodes per phrase. Every phrase recurs often enough for a
  language-conditioned policy to tie it to its block; the expected count is about 150.

These thresholds are engineering judgment calibrated to the planned dataset size, not values
derived from theory. Their role is to find holes in the data cheaply; the data-scaling curve and
the rollout comparison decide whether the amount is enough.

**When the policy cannot pick up a block.** Collection cannot guarantee that a policy learns the
basic skill. That also depends on the policy, its training and the rollout. Collection can remove
the data-side causes, and rollout videos show which cause applies.

The evaluation counts an episode as a success only when all three blocks are in the box. A policy
that places two blocks scores the same as one that places none. The number of blocks in the box at
the end of each rollout episode, read from the video, shows how far the policy gets.

| Symptom in the rollout video | Likely data-side cause | What collection can change |
|---|---|---|
| The arm stops above a block, or hesitates, and never descends | Standing-still frames: one observation labelled both "wait" and "go" | Adaptive phases (§3.4); check `idle.png` |
| The gripper closes 1–2 cm beside the block, and the arm carries on empty | No examples off the ideal path | Pushes (§3.5); more episodes near the evaluation layout |
| Failures only in some table areas or light conditions | Sparse data there | `store.py compare`, then a targeted profile (§6, step 5) |
| Moves toward the wrong block | Ambiguous order (not expected here) | None needed: the state machine always takes green, blue, red, whatever the wording |
| Nothing sensible, even at positions well inside the data | Training settings, or a mismatch between data and rollout | `check_trainable.py`, then the training settings |

## 6. Plan and budget

1. **Pilot** (no recording): the shipped configuration as a baseline, plus `v1_mix`,
   `v1_mix_adaptive` and `v1_mix_perturb`, 20–40 attempts each. Outputs: success rate per
   scenario, successful episodes per hour, the choice of fixed or adaptive phases, whether to
   record with pushes, and `--num_envs`.
2. **Round 1**: `toyblocks-v1`, about 300 successful episodes in sessions of about 120 attempts,
   each with its own seed. Run verify and the report after each session.
3. **Gap filling**: sessions with `fill_profile.json` until the specs are met.
4. **Upload**: one Hugging Face repository per dataset version, tagged `v3.0` (LeRobot resolves
   Hub datasets by this tag). An early partial upload lets the training teammate test the
   pipeline.
5. **Evaluation feedback**: the rollout teammate's logs (`outputs/rollout/*.jsonl`) are compared
   with the dataset under the same specs (`scripts/store.py compare`). Failure modes that coincide
   with sparse data become a targeted profile for `toyblocks-v2`. Comparing v1 and v2 policies on
   the same evaluation measures whether the feedback helped.

Recording time is `target episodes / successful episodes per hour`; the pilot measures the
denominator. The GPU instance (RTX 6000 Ada) costs 0.72 credits per hour.

| Measured in the pilot (to fill in) | Baseline | v1_mix | v1_mix_adaptive | v1_mix_perturb |
|---|---|---|---|---|
| Success rate, `eval_dense` | — | | | |
| Success rate, `broad` | — | | | |
| Success rate, overall | | | | |
| Successful episodes per hour | | | | |
| Mean episode length (s) | | | | |
| Standing-still frames (%) | | | | |

## 7. Reproducibility

- Every session's attempt log starts with a header: time, seed, number of environments, the
  applied profile and the git commit of the code.
- `collect.sh` copies the attempt logs and the profile into the dataset's `collection_logs/`, and
  they are uploaded with the dataset.
- Each session uses its own explicit seed. Reusing a seed would repeat the same layouts.
- The upload prints the Hub commit id. Training runs can pin it with `--revision`.

## 8. Limitations

- Scripted demonstrations are near-deterministic for a given layout and teach one way to do the
  task. Pushes (§3.5) add recovery from small deviations of the hand. They do not cover a failed
  grasp or a dropped block, because failed attempts are not recorded and the state machine never
  re-grasps.
- Only start positions, light and wording vary. Block orientation, colours and the box position
  are fixed, as in the evaluation.
- Success rates in the broad regions are unknown until the pilot. If the state machine fails
  more often far from the robot, the successful episodes under-represent those areas. The
  attempt log and the report make this visible, and the gap-filling step re-weights it.
