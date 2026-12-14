#!/usr/bin/env bash
# Record Toy Blocks Collection demonstrations with the state machine and a collection profile.
#
#   bash scripts/toy_blocks/collect.sh --name toyblocks-v1 --profile v1_mix --attempts 200 --seed 101
#   bash scripts/toy_blocks/collect.sh --pilot --profile v1_mix --attempts 40 --seed 1     # no recording
#
# What it does
#   * Activates the simulator environment (.venv-sim) unless it is active already.
#   * Records into datasets/${HF_USER}/<name>. If that dataset exists, it appends (--resume): run it
#     again with a NEW --seed to add more episodes; --attempts counts the new attempts only.
#   * Writes every attempt, successful or not, with its start conditions to
#     outputs/collection/<name>/attempts_<time>.jsonl, prints the success statistics at the end and
#     copies the log and the profile into datasets/${HF_USER}/<name>/collection_logs/ (uploaded with
#     the dataset, so the team knows how it was collected).
#
# Run it inside tmux: a closed SSH connection then does not stop the recording.
# To stop early press Ctrl+C ONCE and wait: generate.py finishes the dataset files first. Killing it
# (closing the terminal, kill -9, a second interrupt of the whole tmux session) can corrupt the dataset.
#
# Options
#   --name NAME         Dataset name (repo id ${HF_USER}/NAME). Required unless --pilot.
#   --profile P         Profile name in collection_profiles/toy_blocks/ (v1_mix, v1_mix_adaptive, ...),
#                       a path to a profile file, or "none" (the task configuration as shipped).
#   --attempts N        New attempts in this session (successful or not). Required.
#   --seed S            Random seed (default: current time). Use a different seed in every session.
#   --num-envs N        Environments simulated side by side (default 4).
#   --threads N         Image-writer threads (default 8; 0 writes frames in the main loop).
#   --pilot             Run the state machine without recording; only the attempt log is written.
#   --gui               Open the Isaac Sim window (needs a desktop, e.g. VNC; DISPLAY=:1).
#   --dry-run           Print the command and exit.
#   -- ARGS             Further arguments for scripts/datagen/generate.py.

set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK="HCIS-ToyBlocksCollection-SingleArm-v0"
PROFILE_DIR="${ROOT}/collection_profiles/toy_blocks"

NAME="" PROFILE="v1_mix" ATTEMPTS="" SEED="" NUM_ENVS=4 THREADS=8 PILOT=0 GUI=0 DRY_RUN=0
EXTRA=()

die() { echo "collect.sh: $*" >&2; exit 2; }
usage() { sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit "${1:-0}"; }
is_uint() { [[ "$1" =~ ^[0-9]+$ ]]; }

while [[ $# -gt 0 ]]; do
    case "$1" in
        --name) NAME="${2:-}"; shift 2 ;;
        --profile) PROFILE="${2:-}"; shift 2 ;;
        --attempts) ATTEMPTS="${2:-}"; shift 2 ;;
        --seed) SEED="${2:-}"; shift 2 ;;
        --num-envs) NUM_ENVS="${2:-}"; shift 2 ;;
        --threads) THREADS="${2:-}"; shift 2 ;;
        --pilot) PILOT=1; shift ;;
        --gui) GUI=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        -h|--help) usage 0 ;;
        --) shift; EXTRA=("$@"); break ;;
        *) die "unknown option '$1' (see --help)" ;;
    esac
done

is_uint "${ATTEMPTS}" && [[ "${ATTEMPTS}" -gt 0 ]] || die "--attempts must be a whole number > 0"
is_uint "${NUM_ENVS}" && [[ "${NUM_ENVS}" -gt 0 ]] || die "--num-envs must be a whole number > 0"
is_uint "${THREADS}" || die "--threads must be a whole number"
[[ -z "${SEED}" ]] || is_uint "${SEED}" || die "--seed must be a whole number"
SEED="${SEED:-$(date +%s)}"

# Profile: a name in collection_profiles/toy_blocks/, a file, or none.
PROFILE_FILE=""
PROFILE_LABEL="none"
if [[ "${PROFILE}" != "none" ]]; then
    if [[ -f "${PROFILE}" ]]; then
        PROFILE_FILE="$(cd "$(dirname "${PROFILE}")" && pwd)/$(basename "${PROFILE}")"
    elif [[ -f "${PROFILE_DIR}/${PROFILE}.json" ]]; then
        PROFILE_FILE="${PROFILE_DIR}/${PROFILE}.json"
    else
        die "profile '${PROFILE}' not found (names: $(cd "${PROFILE_DIR}" && ls *.json | sed 's/\.json$//' | tr '\n' ' '))"
    fi
    PROFILE_LABEL="$(basename "${PROFILE_FILE}" .json)"
fi

if [[ "${PILOT}" -eq 0 ]]; then
    [[ -n "${NAME}" ]] || die "--name is required when recording (or use --pilot)"
    [[ "${NAME}" =~ ^[A-Za-z0-9._-]+$ ]] || die "--name may only contain letters, digits, '.', '_' and '-'"
    [[ -n "${HF_USER:-}" ]] || die "HF_USER is not set: export HF_USER=<your-huggingface-username>"
fi

# Simulator environment (sets HF_LEROBOT_HOME=<repo>/datasets and changes to the repository root).
if [[ "${VIRTUAL_ENV:-}" != "${ROOT}/.venv-sim" ]]; then
    # shellcheck disable=SC1091
    source "${ROOT}/scripts/sim_env.sh" || die "cannot activate the simulator environment (make install-sim)"
fi
cd "${ROOT}" || exit 2
export HF_LEROBOT_HOME="${HF_LEROBOT_HOME:-${ROOT}/datasets}"

STAMP="$(date +%Y%m%d_%H%M%S)"
CMD=(python scripts/datagen/generate.py
    --task "${TASK}"
    --num_envs "${NUM_ENVS}"
    --seed "${SEED}"
    --device cuda --enable_cameras
    --step_hz 1000)
[[ "${GUI}" -eq 1 ]] || CMD+=(--headless)
[[ -z "${PROFILE_FILE}" ]] || CMD+=(--collection_profile "${PROFILE_FILE}")

EXISTING=0
if [[ "${PILOT}" -eq 1 ]]; then
    LOG_DIR="${ROOT}/outputs/collection/pilot_${PROFILE_LABEL}"
    NUM_DEMOS="${ATTEMPTS}"
else
    DATASET_DIR="${HF_LEROBOT_HOME}/${HF_USER}/${NAME}"
    LOG_DIR="${ROOT}/outputs/collection/${NAME}"
    if [[ -f "${DATASET_DIR}/meta/info.json" ]]; then
        EXISTING="$(python -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["total_episodes"]))' "${DATASET_DIR}/meta/info.json")" \
            || die "cannot read ${DATASET_DIR}/meta/info.json"
        CMD+=(--resume)
    elif [[ -e "${DATASET_DIR}" ]]; then
        die "${DATASET_DIR} exists but has no meta/info.json (a run that stopped before its first episode?). Move it away: mv ${DATASET_DIR} ${DATASET_DIR}.broken"
    fi
    NUM_DEMOS=$(( EXISTING + ATTEMPTS ))
    CMD+=(--record --use_lerobot_recorder --lerobot_dataset_repo_id "${HF_USER}/${NAME}" --image_writer_threads "${THREADS}")
fi
ATTEMPT_LOG="${LOG_DIR}/attempts_${STAMP}.jsonl"
RUN_LOG="${LOG_DIR}/run_${STAMP}.log"
CMD+=(--num_demos "${NUM_DEMOS}" --attempt_log "${ATTEMPT_LOG}")
CMD+=("${EXTRA[@]}")

echo "================================================================================"
if [[ "${PILOT}" -eq 1 ]]; then
    echo " PILOT (nothing is recorded)   profile ${PROFILE_LABEL}   attempts ${ATTEMPTS}"
else
    echo " Dataset  ${HF_USER}/${NAME}   (${EXISTING} episodes now; ${ATTEMPTS} new attempts)"
    echo " Folder   ${DATASET_DIR}"
    echo " Profile  ${PROFILE_LABEL}"
fi
echo " Seed     ${SEED}   envs ${NUM_ENVS}"
echo " Logs     ${ATTEMPT_LOG}"
echo "          ${RUN_LOG}"
echo " Stop early: Ctrl+C ONCE, then wait until the dataset is closed."
echo "================================================================================"
printf ' %q' "${CMD[@]}"; echo
[[ "${DRY_RUN}" -eq 1 ]] && exit 0

if [[ -z "${TMUX:-}" && -z "${STY:-}" ]]; then
    echo "WARNING: not inside tmux/screen; if the SSH connection drops, the recording stops. Starting in 5 s (Ctrl+C to cancel)."
    sleep 5 || exit 130
fi

mkdir -p "${LOG_DIR}"
INTERRUPTED=0
# Ctrl+C reaches generate.py, which stops after the current step and closes the dataset. This shell
# waits for it (the trap runs afterwards) and tee -i keeps the log pipe open meanwhile.
trap 'INTERRUPTED=1' INT
START_TIME=$(date +%s)
PYTHONUNBUFFERED=1 "${CMD[@]}" 2>&1 | tee -i "${RUN_LOG}"
STATUS=${PIPESTATUS[0]}
trap - INT
ELAPSED=$(( $(date +%s) - START_TIME ))

echo
echo "================================================================================"
echo " generate.py exited with status ${STATUS} after $(( ELAPSED / 60 )) min$([[ ${INTERRUPTED} -eq 1 ]] && echo ' (interrupted)')"
if [[ -s "${ATTEMPT_LOG}" ]]; then
    python "${ROOT}/scripts/toy_blocks/attempt_stats.py" "${ATTEMPT_LOG}" --json "${LOG_DIR}/stats_${STAMP}.json"
else
    echo " No attempt log was written (the simulator stopped before the first attempt; see ${RUN_LOG})."
fi

if [[ "${PILOT}" -eq 0 && -f "${DATASET_DIR}/meta/info.json" ]]; then
    NOW="$(python -c 'import json, sys; print(int(json.load(open(sys.argv[1]))["total_episodes"]))' "${DATASET_DIR}/meta/info.json" 2>/dev/null || echo '?')"
    # Only now: LeRobot refuses to create a dataset in a folder that exists already.
    mkdir -p "${DATASET_DIR}/collection_logs"
    [[ ! -s "${ATTEMPT_LOG}" ]] || cp "${ATTEMPT_LOG}" "${DATASET_DIR}/collection_logs/"
    [[ -z "${PROFILE_FILE}" ]] || cp "${PROFILE_FILE}" "${DATASET_DIR}/collection_logs/profile_${PROFILE_LABEL}.json"
    echo " Dataset ${HF_USER}/${NAME}: ${EXISTING} -> ${NOW} episodes"
    echo " Next:   bash scripts/toy_blocks/verify.sh ${NAME}"
    echo "         (general env) python scripts/toy_blocks/dataset_report.py ${NAME}"
fi
echo "================================================================================"
exit "${STATUS}"
