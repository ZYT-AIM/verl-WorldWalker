#!/usr/bin/env bash
set -euo pipefail
VERL_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
PI_ROOT="${VERL_ROOT}/WorldWalker-Harness/third_party/pi-agent"
: "${NODE_BIN:=$(command -v node)}"
export PATH="$(dirname "${NODE_BIN}"):${PATH}"
test -f "${PI_ROOT}/package-lock.json"
cd "${PI_ROOT}"
if [[ "${NAV_NPM_OFFLINE:-0}" == 1 ]]; then
    : "${NAV_NPM_CACHE:?Set the npm cache for the bundled package-lock.json}"
    HUSKY=0 npm ci --offline --cache "${NAV_NPM_CACHE}" --ignore-scripts --no-audit --no-fund
else
    HUSKY=0 npm ci --ignore-scripts --no-audit --no-fund
fi
npm run build:offline
node --input-type=module -e 'await import("./packages/coding-agent/dist/index.js")'
