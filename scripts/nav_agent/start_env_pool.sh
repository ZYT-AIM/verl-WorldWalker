#!/usr/bin/env bash
set -euo pipefail

VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
: "${NAV_POOL_DIR:?Set one shared pool directory for every Pod}"
: "${NAV_POOL_SOURCE_SHA:?Set the source SHA-256}"
[[ "${NAV_POOL_SOURCE_SHA}" =~ ^[0-9a-f]{64}$ ]]
NAV_POOL_WORKER_ID=${NAV_POOL_WORKER_ID:-$(hostname)}
NAV_POOL_RANK=${NAV_POOL_RANK:-${RANK:-}}
if [[ -z "${NAV_POOL_RANK}" ]]; then
    if [[ "${NAV_POOL_WORKER_ID}" == *-master-0 ]]; then
        NAV_POOL_RANK=0
    elif [[ "${NAV_POOL_WORKER_ID}" =~ -worker-([0-9]+)$ ]]; then
        NAV_POOL_RANK=$((BASH_REMATCH[1] + 1))
    else
        echo 'Set NAV_POOL_RANK for a non-DLC hostname' >&2
        exit 2
    fi
fi
[[ "${NAV_POOL_RANK}" =~ ^[0-9]+$ ]]
NAV_POOL_ROUTER_ONLY=${NAV_POOL_ROUTER_ONLY:-0}
if [[ "${NAV_POOL_ROUTER_ONLY}" != 0 && "${NAV_POOL_ROUTER_ONLY}" != 1 ]] || \
    [[ "${NAV_POOL_ROUTER_ONLY}" == 1 && "${NAV_POOL_RANK}" != 0 ]]; then
    echo 'NAV_POOL_ROUTER_ONLY must be 0, or 1 on rank zero' >&2
    exit 2
fi
export NAV_SERVICE_PORT=${NAV_SERVICE_PORT:-8090}
export NAV_RENDER_PORT=${NAV_RENDER_PORT:-7040}
NAV_POOL_PORT=${NAV_POOL_PORT:-8091}
if [[ -z "${NAV_SERVICE_HOST:-}" ]]; then
    NAV_SERVICE_HOST=$(python3 - <<'PY'
import ipaddress
import subprocess

addresses = [ipaddress.ip_address(ip) for ip in subprocess.check_output(["hostname", "-I"], text=True).split()]
addresses = [str(ip) for ip in addresses if ip.version == 4 and not ip.is_loopback]
addresses.sort(key=lambda ip: (not ipaddress.ip_address(ip).is_private, ip))
if not addresses:
    raise RuntimeError("Set NAV_SERVICE_HOST to a routable worker address")
print(addresses[0])
PY
)
fi
export NAV_SERVICE_LOG_DIR="${NAV_POOL_DIR}/nodes/${NAV_POOL_WORKER_ID}/attempt-$(date -u +%Y%m%dT%H%M%SZ)-$$"
mkdir -p "$(dirname "${NAV_SERVICE_LOG_DIR}")" "${NAV_POOL_DIR}/registry"
mkdir "${NAV_SERVICE_LOG_DIR}"
export NAV_POOL_WORKER_ID NAV_POOL_RANK NAV_POOL_ROUTER_ONLY NAV_SERVICE_HOST NAV_POOL_PORT NAV_POOL_SOURCE_SHA
python3 - <<'PY'
import json
import os
import time
from pathlib import Path

value = {"time": time.time(), "worker_id": os.environ["NAV_POOL_WORKER_ID"],
         "rank": int(os.environ["NAV_POOL_RANK"]), "source_sha": os.environ["NAV_POOL_SOURCE_SHA"],
         "router_only": os.environ["NAV_POOL_ROUTER_ONLY"] == "1",
         "worker_url": f"http://{os.environ['NAV_SERVICE_HOST']}:{os.environ['NAV_SERVICE_PORT']}",
         "pool_url": f"http://{os.environ['NAV_SERVICE_HOST']}:{os.environ['NAV_POOL_PORT']}",
         "status": "starting_not_accepted"}
Path(os.environ["NAV_SERVICE_LOG_DIR"], "identity.json").write_text(json.dumps(value, indent=2) + "\n")
print(json.dumps(value))
PY

env_pid=
registry_pid=
router_pid=
cleanup() {
    trap - EXIT INT TERM
    local live_jobs pid
    live_jobs=$(jobs -pr; jobs -ps)
    live_jobs=" ${live_jobs//$'\n'/ } "
    for pid in "${registry_pid}" "${router_pid}" "${env_pid}"; do
        if [[ -n "${pid}" && "${live_jobs}" == *" ${pid} "* ]]; then
            kill -TERM "${pid}" 2>/dev/null || true
            kill -CONT "${pid}" 2>/dev/null || true
        fi
    done
    wait || true
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
children=()
if [[ "${NAV_POOL_ROUTER_ONLY}" == 0 ]]; then
    bash "${VERL_ROOT}/scripts/nav_agent/start_env_service.sh" &
    env_pid=$!
    renderer_args=()
    if [[ -n "${NAV_OBJECTNAV_RENDER_MANIFEST:-}" ]]; then
        renderer_args+=(--objectnav-render-url "http://127.0.0.1:${NAV_OBJECTNAV_RENDER_PORT:-7041}")
    fi
    python3 "${VERL_ROOT}/verl/experimental/nav_agent/service_registry.py" \
        --registry-dir "${NAV_POOL_DIR}/registry" --worker-id "${NAV_POOL_WORKER_ID}" \
        --gateway-url "http://${NAV_SERVICE_HOST}:${NAV_SERVICE_PORT}" \
        --render-url "http://127.0.0.1:${NAV_RENDER_PORT}" --source-sha "${NAV_POOL_SOURCE_SHA}" \
        "${renderer_args[@]}" \
        >"${NAV_SERVICE_LOG_DIR}/registry.log" 2>&1 &
    registry_pid=$!
    children+=("${env_pid}" "${registry_pid}")
fi
if [[ "${NAV_POOL_RANK}" == 0 ]]; then
    python3 "${VERL_ROOT}/verl/experimental/nav_agent/pool_router.py" \
        --registry-dir "${NAV_POOL_DIR}/registry" --port "${NAV_POOL_PORT}" \
        >"${NAV_SERVICE_LOG_DIR}/router.log" 2>&1 &
    router_pid=$!
    children+=("${router_pid}")
fi
wait -n "${children[@]}"
