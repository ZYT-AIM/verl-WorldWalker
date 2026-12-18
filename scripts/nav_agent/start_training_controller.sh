#!/usr/bin/env bash
set -euo pipefail
: "${NAV_CONTROLLER_DIRECTORY:?}"
: "${NAV_CONTROLLER_SOURCE_SHA:?}"
: "${NAV_POOL_WORKER_ID:?}"
: "${NAV_CONTROLLER_MODEL_PATH:?Set the movement controller model directory}"
unset HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_ADDR MASTER_PORT GROUP_RANK ROLE_RANK ROLE_WORLD_SIZE
unset SGLANG_MM_PRECOMPUTE_HASH VLN_TRITON_CACHE_DIR VLN_TORCHINDUCTOR_CACHE_DIR
export NO_PROXY='*' no_proxy='*'
for key in HF_HOME TRITON_CACHE_DIR TORCHINDUCTOR_CACHE_DIR CUDA_CACHE_PATH PYTORCH_KERNEL_CACHE_PATH TORCH_EXTENSIONS_DIR FLASHINFER_WORKSPACE_BASE SGLANG_CACHE_DIR; do
    export "$key=$XDG_CACHE_HOME/${key,,}"
    mkdir -p "${!key}"
done
python3 - <<'PY_IDENTITY'
import ipaddress
import json
import os
import subprocess
import time
from pathlib import Path

addresses = [ipaddress.ip_address(ip) for ip in subprocess.check_output(["hostname", "-I"], text=True).split()]
addresses = [str(ip) for ip in addresses if ip.version == 4 and not ip.is_loopback]
addresses.sort(key=lambda ip: (not ipaddress.ip_address(ip).is_private, ip))
assert addresses, "No routable Worker IP"
root = Path(os.environ["NAV_CONTROLLER_DIRECTORY"])
root.mkdir(parents=True, exist_ok=False)
identity = dict(time=time.time(), worker_id=os.environ["NAV_POOL_WORKER_ID"],
                source_sha=os.environ["NAV_CONTROLLER_SOURCE_SHA"], url=f"http://{addresses[0]}:28910")
temporary = root / "identity.tmp"
temporary.write_text(json.dumps(identity) + "\n")
temporary.replace(root / "identity.json")
print(json.dumps(identity), flush=True)
PY_IDENTITY
VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
export VLN_SGLANG_MODEL_PATH="${NAV_CONTROLLER_MODEL_PATH}"
export VLN_SGLANG_SERVED_MODEL=Qwen3.6-35B
export VLN_SGLANG_PORT=28910 VLN_SGLANG_TP_SIZE=2 VLN_SGLANG_DP_SIZE=8
export VLN_SGLANG_CONTEXT_LENGTH=262144 VLN_SGLANG_MEM_FRACTION=0.8
export VLN_SGLANG_CHAT_TEMPLATE=
export VLN_SGLANG_LOCAL_CACHE="${XDG_CACHE_HOME}/controller"
exec bash "${VERL_ROOT}/WorldWalker-Harness/serving/sglang/start-qwen3.6-35b-a3b.sh" \
    --tokenizer-worker-num 16
