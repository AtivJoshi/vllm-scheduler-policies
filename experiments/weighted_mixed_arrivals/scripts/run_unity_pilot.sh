#!/usr/bin/env bash

# PROTOTYPE-PRICING: Run the smallest FCFS / strict-priority / priced-LP pilot
# inside one Unity GPU allocation. This script never submits Slurm work itself.
# It intentionally does not use "set -euo pipefail".

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

source "${REPO_ROOT}/experiments/common/env.sh" || exit 1
source "${REPO_ROOT}/experiments/common/run_lib.sh" || exit 1
cd "${REPO_ROOT}" || exit 1

if ! experiment_require_compute_context_hint; then
  exit 1
fi

RUN_ROOT="${1:-/home/atjoshi_umass_edu/vllm-sched/results/$(date -u '+%Y%m%dT%H%M%SZ')_weighted_mixed_arrivals_pilot}"
TRACE="${EXPERIMENT_DIR}/traces/pilot_burst.jsonl"
MODEL="Qwen/Qwen3-0.6B"
SERVED_MODEL_NAME="qwen3-0.6b"
HOST="127.0.0.1"
# PROTOTYPE-PRICING: Derive a high local port from the Slurm id so colocated
# jobs cannot make the health check succeed against another user's server.
JOB_NUMBER="${SLURM_JOB_ID:-0}"
PORT="$((18000 + JOB_NUMBER % 20000))"
SERVER_PID=""

mkdir -p "${RUN_ROOT}"

cleanup_server() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
    # PROTOTYPE-PRICING: Stop only the PID launched by this variant and bound
    # cleanup so a failed server cannot hold the GPU allocation indefinitely.
    local elapsed="0"
    while kill -0 "${SERVER_PID}" 2>/dev/null && [ "${elapsed}" -lt 20 ]; do
      sleep 1
      elapsed="$((elapsed + 1))"
    done
    if kill -0 "${SERVER_PID}" 2>/dev/null; then
      kill -9 "${SERVER_PID}" 2>/dev/null || true
    fi
    wait "${SERVER_PID}" 2>/dev/null || true
  fi
  SERVER_PID=""
}

trap cleanup_server EXIT INT TERM

wait_for_server() {
  local attempt
  attempt="0"
  # PROTOTYPE-PRICING: Unity NFS/import startup can exceed three minutes even
  # before eager model loading; this bound covers startup, not benchmark time.
  while [ "${attempt}" -lt 360 ]; do
    if curl -fsS "http://${HOST}:${PORT}/health" >/dev/null 2>&1; then
      return 0
    fi
    if ! kill -0 "${SERVER_PID}" 2>/dev/null; then
      return 1
    fi
    sleep 1
    attempt="$((attempt + 1))"
  done
  return 1
}

warm_up_server() {
  local variant_dir="$1"
  # PROTOTYPE-PRICING: Exclude first-request compilation and CUDA graph warmup
  # from every measured trace, including the first server in the Slurm job.
  curl -fsS \
    -H 'Content-Type: application/json' \
    -d '{"model":"qwen3-0.6b","prompt":"warmup","max_tokens":8,"temperature":0,"ignore_eos":true}' \
    "http://${HOST}:${PORT}/v1/completions" \
    > "${variant_dir}/warmup_response.json"
}

run_variant() {
  local label="$1"
  local scheduler="$2"
  local scheduling_policy="$3"
  local send_priority="$4"
  local variant_dir="${RUN_ROOT}/${label}"
  local scheduler_log="${variant_dir}/scheduler_iter.jsonl"
  local client_args

  mkdir -p "${variant_dir}"
  export SCHEDULER_POLICIES_ITER_LOG="${scheduler_log}"

  # PROTOTYPE-PRICING: A common 32-token fluid chunk makes value density
  # comparable across 32-token and 256-token prefills.
  bash "${REPO_ROOT}/scripts/serve.sh" \
    --scheduler "${scheduler}" \
    --model "${MODEL}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len 512 \
    --max-num-batched-tokens 32 \
    --max-num-seqs 1 \
    --gpu-memory-utilization 0.50 \
    -- \
    --scheduling-policy "${scheduling_policy}" \
    --enforce-eager \
    --seed 0 > "${variant_dir}/server.log" 2>&1 &
  SERVER_PID="$!"
  echo "${SERVER_PID}" > "${variant_dir}/server.pid"

  if ! wait_for_server; then
    echo "ERROR: ${label} server did not become healthy" >&2
    tail -n 80 "${variant_dir}/server.log" >&2
    cleanup_server
    return 1
  fi
  if ! warm_up_server "${variant_dir}"; then
    echo "ERROR: ${label} warm-up request failed" >&2
    cleanup_server
    return 1
  fi

  client_args=(
    "${PYTHON_BIN}"
    "${SCRIPT_DIR}/run_trace.py"
    --trace "${TRACE}"
    --output "${variant_dir}/client.jsonl"
    --base-url "http://${HOST}:${PORT}"
    --model "${SERVED_MODEL_NAME}"
  )
  if [ "${send_priority}" = "1" ]; then
    client_args+=(--send-priority)
  fi

  "${client_args[@]}" > "${variant_dir}/client.log" 2>&1
  local client_rc="$?"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/analyze_trace.py" \
    --input "${variant_dir}/client.jsonl" \
    --output "${variant_dir}/summary.json" \
    > "${variant_dir}/summary.log" 2>&1
  local analysis_rc="$?"

  cleanup_server
  if [ "${client_rc}" != "0" ] || [ "${analysis_rc}" != "0" ]; then
    echo "ERROR: ${label} failed client=${client_rc} analysis=${analysis_rc}" >&2
    return 1
  fi
  echo "completed=${label}"
  return 0
}

{
  echo "change_marker=PROTOTYPE-PRICING"
  echo "run_root=${RUN_ROOT}"
  echo "hostname=$(hostname -s)"
  echo "slurm_job_id=${SLURM_JOB_ID:-}"
  "${PYTHON_BIN}" --version
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > "${RUN_ROOT}/environment.txt" 2>&1

if [ "${SKIP_TESTS:-0}" = "1" ]; then
  echo "tests_skipped_after_same-code_retry=1" > "${RUN_ROOT}/pytest.log"
else
  "${PYTHON_BIN}" -m pytest -q \
    tests/test_primal_lp_solver.py \
    tests/test_primal_lp_extraction.py \
    tests/test_primal_lp_dry_run.py \
    tests/test_primal_lp_prototype.py \
    tests/test_weighted_mixed_arrivals.py \
    > "${RUN_ROOT}/pytest.log" 2>&1
  test_rc="$?"
  if [ "${test_rc}" != "0" ]; then
    echo "ERROR: targeted tests failed; see ${RUN_ROOT}/pytest.log" >&2
    exit "${test_rc}"
  fi
fi

run_variant "fcfs" "default" "fcfs" "0" || exit 1
run_variant "strict_priority" "default" "priority" "1" || exit 1
run_variant "priced_lp" "primal_lp_prototype" "priority" "1" || exit 1

echo "pilot_completed=${RUN_ROOT}"
