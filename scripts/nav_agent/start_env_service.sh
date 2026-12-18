#!/usr/bin/env bash
set -euo pipefail

VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
NAV_ROOT="${VERL_ROOT}/WorldWalker-Harness"
if [[ ! -f "${NAV_ROOT}/third_party/pi-agent/packages/coding-agent/dist/index.js" ]]; then
    echo 'Run scripts/nav_agent/prepare_runtime.sh before starting the environment service' >&2
    exit 2
fi
: "${NAV_SERVICE_LOG_DIR:?Set a persistent service log directory}"
NAV_SERVICE_PORT=${NAV_SERVICE_PORT:-8090}
NAV_RENDER_PORT=${NAV_RENDER_PORT:-7040}
NAV_SESSION_CAPACITY=${NAV_SESSION_CAPACITY:-16}
NAV_RENDER_WORKERS=${NAV_RENDER_WORKERS:-16}
NODE_BIN=${NODE_BIN:-$(command -v node)}
mkdir -p "${NAV_SERVICE_LOG_DIR}"

export CUDA_VISIBLE_DEVICES=
export PYTHONPATH="${VERL_ROOT}:${NAV_ROOT}/src:${PYTHONPATH:-}"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1

renderer_pid=
objectnav_pid=
objectnav_args=()
gateway_pid=
cleanup() {
    trap - EXIT INT TERM
    for pid in "${gateway_pid}" "${renderer_pid}" "${objectnav_pid}"; do
        if [[ -n "${pid}" ]]; then kill -TERM -- "-${pid}" 2>/dev/null || true; fi
    done
    wait || true
}
trap cleanup EXIT INT TERM
setsid bash "${NAV_ROOT}/src/worldwalker_harness/simulators/remote_habitat/start.sh" \
    --host 127.0.0.1 --port "${NAV_RENDER_PORT}" --workers "${NAV_RENDER_WORKERS}" \
    --scene-cache-size "${NAV_RENDER_CACHE_SIZE:-64}" --queue-size "${NAV_RENDER_QUEUE_SIZE:-256}" \
    >"${NAV_SERVICE_LOG_DIR}/renderer.log" 2>&1 &
renderer_pid=$!
python3 - "${NAV_RENDER_PORT}" "${renderer_pid}" <<'PY'
import os
import sys
import time
from urllib.request import ProxyHandler, build_opener

opener = build_opener(ProxyHandler({}))
deadline = time.monotonic() + 180
while True:
    os.kill(int(sys.argv[2]), 0)
    try:
        with opener.open(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as response:
            if response.status == 200:
                break
    except OSError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("Renderer health check timed out; inspect renderer.log")
    time.sleep(1)
PY
if [[ -n "${NAV_OBJECTNAV_RENDER_MANIFEST:-}" ]]; then
    export OBJECTNAV_MANIFEST="${NAV_OBJECTNAV_RENDER_MANIFEST}"
    export OBJECTNAV_PORT="${NAV_OBJECTNAV_RENDER_PORT:-7041}"
    export OBJECTNAV_RENDER_WORKERS="${NAV_OBJECTNAV_RENDER_WORKERS:-16}"
    export OBJECTNAV_SCENE_CACHE_SIZE="${NAV_OBJECTNAV_RENDER_CACHE_SIZE:-${OBJECTNAV_SCENE_CACHE_SIZE:-20}}"
    setsid bash "${NAV_ROOT}/src/worldwalker_harness/simulators/objectnav/start-mesh.sh" \
        >"${NAV_SERVICE_LOG_DIR}/objectnav-renderer.log" 2>&1 &
    objectnav_pid=$!
    objectnav_args=(--objectnav-render-url "http://127.0.0.1:${OBJECTNAV_PORT}")
    python3 - "${OBJECTNAV_PORT}" "${objectnav_pid}" <<'PY_HEALTH'
import json
import os
import sys
import time
from urllib.request import ProxyHandler, build_opener

opener = build_opener(ProxyHandler({}))
deadline = time.monotonic() + 180
while True:
    os.kill(int(sys.argv[2]), 0)
    try:
        with opener.open(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3) as response:
            health = json.load(response)
        if health.get("backend") == "objectnav" and health.get("assets", 0) > 0:
            break
    except OSError:
        pass
    if time.monotonic() > deadline:
        raise TimeoutError("ObjectNav renderer health check timed out; inspect objectnav-renderer.log")
    time.sleep(1)
PY_HEALTH
fi
setsid python3 "${VERL_ROOT}/verl/experimental/nav_agent/env_service.py" \
    --host 0.0.0.0 --port "${NAV_SERVICE_PORT}" --capacity "${NAV_SESSION_CAPACITY}" \
    --nav-root "${NAV_ROOT}" --output-root "${NAV_SERVICE_LOG_DIR}/sessions" \
    --render-url "http://127.0.0.1:${NAV_RENDER_PORT}" --node "${NODE_BIN}" "${objectnav_args[@]}" \
    >"${NAV_SERVICE_LOG_DIR}/gateway.log" 2>&1 &
gateway_pid=$!
printf 'renderer_pid=%s gateway_pid=%s gateway_port=%s\n' \
    "${renderer_pid}" "${gateway_pid}" "${NAV_SERVICE_PORT}"
wait -n "${renderer_pid}" "${gateway_pid}" ${objectnav_pid:+"${objectnav_pid}"}
