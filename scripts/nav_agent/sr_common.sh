#!/usr/bin/env bash
set -euo pipefail
WORLDWALKER_DRY_RUN=0
case "${1:-}" in
    --dry-run) WORLDWALKER_DRY_RUN=1; shift ;;
    --help|-h)
        cat <<'HELP'
Usage: bash examples/nav_agent/train_sr_<size>.sh [--dry-run]
       bash examples/nav_agent/train_opd_35b_a3b.sh [--dry-run]

Configure WORLDWALKER_DATA_ROOT, WORLDWALKER_DATA_DIR, WORLDWALKER_MODEL_ROOT,
WORLDWALKER_MODEL_PATH, WORLDWALKER_OUTPUT_DIR and NAV_CONTROLLER_MODEL_PATH
and WORLDWALKER_VIEW_SETTING (single-view, three-view or four-view)
as needed. Data defaults to /opt/worldwalker. Model weights and outputs default
to ../../models and ../../runs relative to the repository root.
--dry-run prints the resolved command without starting Ray services.
For OPD, WORLDWALKER_TEACHER_MODEL_PATH selects the 122B RL teacher checkpoint.
HELP
        exit 0 ;;
esac
if (( $# )); then echo "Unexpected argument: $1" >&2; exit 2; fi
: "${WORLDWALKER_VERL_ROOT:?}"
: "${WORLDWALKER_START_MODEL:?}"
cd "${WORLDWALKER_VERL_ROOT}"

export WORLDWALKER_DATA_ROOT="${WORLDWALKER_DATA_ROOT:-/opt/worldwalker}"
export WORLDWALKER_DATA_DIR="${WORLDWALKER_DATA_DIR:-${WORLDWALKER_DATA_ROOT}/training}"
export WORLDWALKER_MODEL_ROOT="${WORLDWALKER_MODEL_ROOT:-${WORLDWALKER_VERL_ROOT}/../../models}"
export WORLDWALKER_OUTPUT_DIR="${WORLDWALKER_OUTPUT_DIR:-${WORLDWALKER_VERL_ROOT}/../../runs}"
export WORLDWALKER_RUNTIME="${WORLDWALKER_RUNTIME:-${WORLDWALKER_DATA_ROOT}/runtime}"
export WORLDWALKER_VIEW_SETTING="${WORLDWALKER_VIEW_SETTING:-single-view}"
export WORLDWALKER_VLN_DATA="${WORLDWALKER_VLN_DATA:-${WORLDWALKER_DATA_ROOT}/assets/data}"
export WORLDWALKER_NAV_VENV="${WORLDWALKER_NAV_VENV:-${WORLDWALKER_RUNTIME}/navigation-venv}"
export NAV_CONTROLLER_MODEL_PATH="${NAV_CONTROLLER_MODEL_PATH:-${WORLDWALKER_MODEL_ROOT}/Qwen3.6-35B-A3B}"
MODEL_BASE="${WORLDWALKER_MODEL_PATH:-${WORLDWALKER_MODEL_ROOT}/${WORLDWALKER_START_MODEL}}"
PROJECT_NAME="${WORLDWALKER_PROJECT_NAME:-WorldWalker_RL}"
EXPR_NAME="${WORLDWALKER_EXPERIMENT}"
RUN_DIR="${WORLDWALKER_OUTPUT_DIR}/${EXPR_NAME}"
DEFAULT_LOCAL_DIR="${RUN_DIR}/checkpoints"
ROLLOUT_DATA_DIR="${RUN_DIR}/rollout"
VALIDATION_DATA_DIR="${RUN_DIR}/validation"
export TENSORBOARD_DIR="${RUN_DIR}/tensorboard"
export VLN_TRITON_CACHE_DIR="${WORLDWALKER_OUTPUT_DIR}/cache/triton"
export VLN_TORCHINDUCTOR_CACHE_DIR="${WORLDWALKER_OUTPUT_DIR}/cache/torchinductor"
export PYTHONPATH="${WORLDWALKER_VERL_ROOT}:${WORLDWALKER_VERL_ROOT}/WorldWalker-Harness/src:${PYTHONPATH:-}"

if [[ -n "${PPU_SDK:-}" ]]; then
    export CUDA_PATH="${CUDA_PATH:-${PPU_SDK}/CUDA_SDK}"
    export PATH="${CUDA_PATH}/bin:${PPU_SDK}/bin:${PATH}"
    export LD_LIBRARY_PATH="${CUDA_PATH}/lib64:${PPU_SDK}/lib:${PPU_SDK}/sailSHMEM/lib:${PPU_SDK}/targets/x86_64-linux/lib:${LD_LIBRARY_PATH:-}"
    export LIBRARY_PATH="${CUDA_PATH}/lib64:${PPU_SDK}/lib:${LIBRARY_PATH:-}"
fi
export CUDA_PATH="${CUDA_PATH:-${CUDA_HOME:-/usr/local/cuda}}"
export CUDA_HOME="${CUDA_HOME:-${CUDA_PATH}}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 VLLM_USE_V1=1 VLLM_ALLREDUCE_USE_SYMM_MEM=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False SGLANG_MM_PRECOMPUTE_HASH=1
export TQ_SIMPLE_STORAGE_SEND_RECV_TIMEOUT=1800

export NAV_SAVE_CONTENTS="${NAV_SAVE_CONTENTS:-native}"
export NAV_VALIDATION_SAVE_CONTENTS="${NAV_VALIDATION_SAVE_CONTENTS:-${NAV_SAVE_CONTENTS}}"
export NAV_REWARD_TYPE=SR
export NAV_SESSION_CAPACITY=64 NAV_RENDER_WORKERS=8 NAV_RENDER_CACHE_SIZE=32
export NAV_RENDER_QUEUE_SIZE=128 NAV_OBJECTNAV_RENDER_WORKERS=8 NAV_OBJECTNAV_RENDER_CACHE_SIZE=10
export NAV_OBJECTNAV_RENDER_MANIFEST="${NAV_OBJECTNAV_RENDER_MANIFEST:-${WORLDWALKER_DATA_DIR}/nav4/render_assets.jsonl}"
export NAV_TRAINING_ENV_SOURCE_REPO="${WORLDWALKER_VERL_ROOT}"
case "${WORLDWALKER_VIEW_SETTING}" in
    single-view|three-view|four-view) ;;
    *) echo 'WORLDWALKER_VIEW_SETTING must be single-view, three-view or four-view' >&2; exit 2 ;;
esac

{
    IFS= read -r train_path
    IFS= read -r test_path
} < <(python3 - <<'PY'
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, 'verl/experimental/nav_agent')
from data import VALIDATION_SPLITS

root = Path(os.environ['WORLDWALKER_DATA_DIR']).expanduser().resolve()
print(json.dumps([str(root / dataset / 'train.parquet') for dataset in VALIDATION_SPLITS]))
print(json.dumps([str(root / dataset / f'{split}.parquet') for dataset, (split, _) in VALIDATION_SPLITS.items()]))
PY
)

if [[ "${WORLDWALKER_DRY_RUN}" == 1 ]]; then
    NAV_GATEWAY_URL=http://gateway.example.invalid
    NAV_CONTROLLER_MODEL_URL=http://controller.example.invalid/v1
else
    python3 - "${MODEL_BASE}" "${train_path}" "${test_path}" <<'PY'
import json
import os
from pathlib import Path
import sys
root = Path(os.environ['WORLDWALKER_VERL_ROOT']).resolve()
harness = (root / 'WorldWalker-Harness').resolve()
output = Path(os.environ['WORLDWALKER_OUTPUT_DIR']).resolve()
if output.is_relative_to(root) or output.is_relative_to(harness):
    raise SystemExit('WORLDWALKER_OUTPUT_DIR must be outside both source directories')
files = [Path(p) for arg in sys.argv[2:] for p in json.loads(arg)]
files += [Path(os.environ['NAV_OBJECTNAV_RENDER_MANIFEST']),
          harness / 'third_party/pi-agent/packages/coding-agent/dist/index.js',
          Path(os.environ['WORLDWALKER_NAV_VENV']) / 'bin/python']
missing = [str(p) for p in files if not p.is_file()]
models = [sys.argv[1], os.environ['NAV_CONTROLLER_MODEL_PATH']]
teacher = os.environ.get('WORLDWALKER_TEACHER_MODEL_PATH')
if teacher:
    models.append(teacher)
missing += [p for p in models if not Path(p).is_dir()]
if missing:
    raise SystemExit('Missing runtime inputs:\n' + '\n'.join(missing))
from verl.experimental.nav_agent.data import verify_validation

for path in map(Path, json.loads(sys.argv[3])):
    verify_validation(path.parent.name, path)
PY
    mkdir -p "${RUN_DIR}"
    source "${WORLDWALKER_VERL_ROOT}/scripts/nav_agent/start_training_env_pool.sh"
fi

worldwalker_train() {
    if [[ "${WORLDWALKER_DRY_RUN}" == 1 ]]; then
        printf 'WORLDWALKER_VIEW_SETTING=%q ' "$WORLDWALKER_VIEW_SETTING"
        printf '%q ' "$@"
        printf '\n'
    else
        nav_training_run "$@"
    fi
}
