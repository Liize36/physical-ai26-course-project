#!/usr/bin/env bash
# Check a Toy Blocks dataset against the team's specs (my_specs/toy_blocks/*.ttl). General environment.
#
#   bash scripts/toy_blocks/verify.sh toyblocks-v1                 # datasets/${HF_USER}/toyblocks-v1
#   bash scripts/toy_blocks/verify.sh path/to/dataset_folder
#
# Puts the dataset into stores/<name> (scripts/store.py ingest; rerun after every new session, it
# rewrites the store), then verifies it with every spec in my_specs/toy_blocks/:
#   object_pose.ttl         blocks around the public evaluation layout (4 x 4 cells, >= 3 each)
#   object_pose_broad.ttl   blocks over the whole reachable table area (5 x 5 cells, >= 2 each)
#   image_augmentation.ttl  light intensity x color temperature (3 x 3 cells, >= 8 each)
#   object_property.ttl     name vs. color wording (>= 30 episodes per phrase)
# The report is a diagnostic: "NOT met" rows tell which areas the next session should target
# (python scripts/toy_blocks/dataset_report.py <name> lists the empty cells and writes a profile for them).
#
# Further arguments go to "scripts/store.py verify" (e.g. --format text, --no-figures).

set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TASK="HCIS-ToyBlocksCollection-SingleArm-v0"
SPEC_DIR="${ROOT}/my_specs/toy_blocks"

[[ $# -ge 1 && "$1" != -* ]] || { sed -n '2,/^$/p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }
TARGET="$1"; shift

if [[ -d "${TARGET}" ]]; then
    DATASET="$(cd "${TARGET}" && pwd)"
else
    [[ -n "${HF_USER:-}" ]] || { echo "verify.sh: HF_USER is not set: export HF_USER=<your-huggingface-username>" >&2; exit 2; }
    DATASET="${ROOT}/datasets/${HF_USER}/${TARGET}"
fi
[[ -f "${DATASET}/meta/info.json" ]] || { echo "verify.sh: ${DATASET} is not a LeRobot dataset (no meta/info.json)" >&2; exit 2; }
NAME="$(basename "${DATASET}")"

cd "${ROOT}" || exit 2
if [[ "${VIRTUAL_ENV:-}" == "${ROOT}/.venv" ]] || ! command -v uv >/dev/null 2>&1; then
    PY=(python)
else
    PY=(uv run python)
fi

"${PY[@]}" scripts/store.py ingest --dataset "${DATASET}" --task "${TASK}" || exit $?
# No --json: store.py cannot write it when a lighting spec is checked (Decimal values); dataset_report.py
# writes the numbers as JSON instead.
"${PY[@]}" scripts/store.py verify --store "stores/${NAME}" \
    --spec "${SPEC_DIR}/object_pose.ttl" "${SPEC_DIR}/object_pose_broad.ttl" \
           "${SPEC_DIR}/image_augmentation.ttl" "${SPEC_DIR}/object_property.ttl" \
    "$@"
STATUS=$?
echo
echo "WARNING lines 'outside the required area/ranges' are expected: the broad scenario and the wider"
echo "light range put some episodes outside the narrower areas of object_pose.ttl and image_augmentation.ttl."
if [[ ${STATUS} -eq 0 ]]; then
    echo "All specs met. Heatmaps: stores/${NAME}/figures/"
else
    echo "Some requirements are NOT met (see above). Heatmaps: stores/${NAME}/figures/"
    echo "Empty cells and a profile that targets them: python scripts/toy_blocks/dataset_report.py ${NAME}"
fi
exit ${STATUS}
