#!/bin/sh
: "${ROLLOUT_DATA_DIR:?Set the trainer rollout directory before starting its environment pool}"
_nav_training_env_repo=$(cd "${NAV_TRAINING_ENV_SOURCE_REPO:-${WORLDWALKER_VERL_ROOT:?Set WORLDWALKER_VERL_ROOT}}" && pwd) || return 1
_nav_training_env_helper="${_nav_training_env_repo}/verl/experimental/nav_agent/training_env_pool.py"
_nav_training_env_dir=$(python3 "${_nav_training_env_helper}" prepare \
    --source-repo "${_nav_training_env_repo}" --log-root "${ROLLOUT_DATA_DIR%/*}" \
    --owner-pid "$$" --expected-workers "${NAV_TRAINING_ENV_WORKERS:-8}" \
    --worker-capacity "${NAV_SESSION_CAPACITY:-128}") || return 1
IFS= read -r _nav_training_env_sha < "${_nav_training_env_dir}/source-sha"
_nav_training_env_pid=
_nav_training_env_waiter=
_nav_training_env_training=
_nav_training_env_training_start=
nav_training_run() {
    python3 "${_nav_training_env_helper}" exec-training --expected-parent "$$" -- "$@" &
    _nav_training_env_training=$!
    _nav_training_env_training_start=$(python3 "${_nav_training_env_helper}" record-training \
        --directory "${_nav_training_env_dir}" --pid "${_nav_training_env_training}") || return 1
    if wait "${_nav_training_env_training}"; then
        _nav_training_env_run_status=0
    else
        _nav_training_env_run_status=$?
    fi
    _nav_training_env_training=
    _nav_training_env_training_start=
    return "${_nav_training_env_run_status}"
}
_nav_training_env_cleanup() {
    _nav_training_env_status=$?
    trap - 0 HUP INT TERM
    if [ -n "${_nav_training_env_pid}" ]; then
        set -- stop --directory "${_nav_training_env_dir}" --pid "${_nav_training_env_pid}"
        if [ -n "${_nav_training_env_waiter}" ]; then
            set -- "$@" --waiter-pid "${_nav_training_env_waiter}"
        fi
        if [ -n "${_nav_training_env_training}" ]; then
            set -- "$@" --training-pid "${_nav_training_env_training}"
            if [ -n "${_nav_training_env_training_start}" ]; then
                set -- "$@" --training-start-ticks "${_nav_training_env_training_start}"
            fi
        fi
        if python3 "${_nav_training_env_helper}" "$@"; then
            if [ -n "${_nav_training_env_waiter}" ]; then
                wait "${_nav_training_env_waiter}" || true
            fi
            if [ -n "${_nav_training_env_training}" ]; then
                wait "${_nav_training_env_training}" || true
            fi
            wait "${_nav_training_env_pid}" || true
        else
            echo "Environment pool cleanup failed; inspect ${_nav_training_env_dir}" >&2
            [ "${_nav_training_env_status}" -ne 0 ] || _nav_training_env_status=1
        fi
    fi
    exit "${_nav_training_env_status}"
}
trap _nav_training_env_cleanup 0
trap 'exit 129' HUP
trap 'exit 130' INT
trap 'exit 143' TERM
NAV_SESSION_CAPACITY="${NAV_SESSION_CAPACITY:-128}" NAV_RENDER_WORKERS="${NAV_RENDER_WORKERS:-16}" \
    NAV_RENDER_CACHE_SIZE="${NAV_RENDER_CACHE_SIZE:-64}" NAV_RENDER_QUEUE_SIZE="${NAV_RENDER_QUEUE_SIZE:-256}" \
    VLN_RENDER_THREADS_PER_WORKER="${VLN_RENDER_THREADS_PER_WORKER:-4}" \
    python3 "${_nav_training_env_repo}/verl/experimental/nav_agent/ray_pool_supervisor.py" \
    --source-repo "${_nav_training_env_repo}" --source-sha "${_nav_training_env_sha}" \
    --pool-root "${_nav_training_env_dir}/pool" --gpu-workers-only --expected-parent "$$" \
    >"${_nav_training_env_dir}/supervisor.log" 2>&1 &
_nav_training_env_pid=$!
python3 "${_nav_training_env_helper}" wait --directory "${_nav_training_env_dir}" \
    --pid "${_nav_training_env_pid}" --timeout "${NAV_POOL_STARTUP_TIMEOUT:-900}" \
    >"${_nav_training_env_dir}/gateway-url" &
_nav_training_env_waiter=$!
if wait "${_nav_training_env_waiter}"; then
    _nav_training_env_waiter=
else
    _nav_training_env_waiter=
    return 1
fi
IFS= read -r NAV_GATEWAY_URL < "${_nav_training_env_dir}/gateway-url"
export NAV_GATEWAY_URL
if [ -n "${NAV_TRAINING_CONTROLLER_WORKER:-}" ]; then
    IFS= read -r NAV_CONTROLLER_MODEL_URL < "${_nav_training_env_dir}/controller-url"
    export NAV_CONTROLLER_MODEL_URL
fi
