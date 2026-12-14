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
and those frames teach a policy to pause. The profile option `adaptive_phases` ends the approach,
move-above-box and lower phases once the hand is within 1 cm of its target and slower than 3 cm/s
for 5 consecutive steps, in every parallel environment (they run in lockstep), and never before 15
steps. The fixed durations remain the upper bound. Hover, grasp, lift and release keep their
fixed durations. `v1_mix_adaptive.json` is `v1_mix` with this
option. We use it only if a pilot shows the same success rate as the fixed phases.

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

## 5. Plan and budget

1. **Pilot** (no recording): the shipped configuration as a baseline, `v1_mix` and
   `v1_mix_adaptive`, 20–40 attempts each. Outputs: success rate per scenario, successful
   episodes per hour, and the choice of fixed or adaptive phases and of `--num_envs`.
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

| Measured in the pilot (to fill in) | Baseline | v1_mix | v1_mix_adaptive |
|---|---|---|---|
| Success rate, `eval_dense` | — | | |
| Success rate, `broad` | — | | |
| Success rate, overall | | | |
| Successful episodes per hour | | | |
| Mean episode length (s) | | | |
| Standing-still frames (%) | | | |

## 6. Reproducibility

- Every session's attempt log starts with a header: time, seed, number of environments, the
  applied profile and the git commit of the code.
- `collect.sh` copies the attempt logs and the profile into the dataset's `collection_logs/`, and
  they are uploaded with the dataset.
- Each session uses its own explicit seed. Reusing a seed would repeat the same layouts.
- The upload prints the Hub commit id. Training runs can pin it with `--revision`.

## 7. Limitations

- Scripted demonstrations are near-deterministic for a given layout. They teach one way to do
  the task, and recovery behaviour is absent.
- Only start positions, light and wording vary. Block orientation, colours and the box position
  are fixed, as in the evaluation.
- Success rates in the broad regions are unknown until the pilot. If the state machine fails
  more often far from the robot, the successful episodes under-represent those areas. The
  attempt log and the report make this visible, and the gap-filling step re-weights it.
