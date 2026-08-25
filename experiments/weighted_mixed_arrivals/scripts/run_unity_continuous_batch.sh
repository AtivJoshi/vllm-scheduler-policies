#!/usr/bin/env bash

# PROTOTYPE-PRICING: Fair, counterbalanced continuous-batching benchmark.
# Native vLLM owns batching/KV/execution in every variant. This script does
# not use `set -euo pipefail`, following the Unity runbook constraint.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXPERIMENT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

source "${REPO_ROOT}/experiments/common/env.sh" || exit 1
source "${REPO_ROOT}/experiments/common/run_lib.sh" || exit 1
cd "${REPO_ROOT}" || exit 1

if ! experiment_require_compute_context_hint; then
  exit 1
fi

RUN_ROOT="${1:-/home/atjoshi_umass_edu/vllm-sched/results/$(date -u '+%Y%m%dT%H%M%SZ')_weighted_continuous_batch}"
MODEL="Qwen/Qwen3-0.6B"
SERVED_MODEL_NAME="qwen3-0.6b"
HOST="127.0.0.1"
JOB_NUMBER="${SLURM_JOB_ID:-0}"
PORT="$((20000 + JOB_NUMBER % 20000))"
# REALISTIC-WORKLOAD-DENSE: Default to exact BurstGPT-sample pairs. The saved
# traces/manifests record every length, so load matching can use exact token
# totals rather than a representative request length.
SIZE_PROFILE="${SIZE_PROFILE:-burstgpt_conversation_896_sample_v1}"
ARRIVAL_RATE="${ARRIVAL_RATE:-7.0}"
BURSTINESS="${BURSTINESS:-1.0}"
# PAPER-ALIGNED-WORKLOAD: Default performance runs independently label each
# request and use raw Poisson gaps, matching ProServe's ShareGPT protocol.
# Historical paired/normalized controls remain available as explicit overrides.
TIER_MODE="${TIER_MODE:-random}"
ARRIVAL_PROCESS="${ARRIVAL_PROCESS:-poisson}"
# BENCHMARK-V2: Used only by phased_poisson; the steady Poisson default and
# all historical commands remain unchanged.
PHASE_MULTIPLIERS="${PHASE_MULTIPLIERS:-0.6,1.5,0.8}"
PREMIUM_PROBABILITY="${PREMIUM_PROBABILITY:-0.5}"
# REALISTIC-WORKLOAD-DENSE: Replace the 96-request mechanism-sized default
# with 512 requests. TRACE_SEED selects one of the saved/reproducible samples.
NUM_REQUESTS="${NUM_REQUESTS:-512}"
TRACE_SEED="${TRACE_SEED:-20260721}"
# REALISTIC-WORKLOAD: Resolve the selected profile rather than assuming the
# module default, so an old paper-scaled ablation remains internally coherent.
SIZE_CLASS_COUNT="$("${PYTHON_BIN}" -c 'import sys; from experiments.weighted_mixed_arrivals.scripts.make_trace import get_size_profile; print(len(get_size_profile(sys.argv[1])[0]))' "${SIZE_PROFILE}")" || exit 1
# PAPER-ALIGNED-WORKLOAD: Raw SLAI rows need an 8K context; scaled/legacy
# profiles retain the previous 1K setting. An explicit override is recorded.
RECOMMENDED_MAX_MODEL_LEN="$("${PYTHON_BIN}" -c 'import sys; from experiments.weighted_mixed_arrivals.scripts.make_trace import recommended_max_model_len; print(recommended_max_model_len(sys.argv[1]))' "${SIZE_PROFILE}")" || exit 1
MAX_MODEL_LEN="${MAX_MODEL_LEN:-${RECOMMENDED_MAX_MODEL_LEN}}"
REQUESTS_PER_VARIANT="${NUM_REQUESTS}"
MIXED_TRACE="${RUN_ROOT}/mixed_${SIZE_PROFILE}_${REQUESTS_PER_VARIANT}_seed_${TRACE_SEED}.jsonl"
# LP-GUIDED-SIZES: Three isolated calibration samples per size class.
CALIBRATION_TRACE="${RUN_ROOT}/calibration_$((3 * SIZE_CLASS_COUNT)).jsonl"
WARMUP_TRACE="${RUN_ROOT}/warmup_batch_8.jsonl"
SLO_CONFIG="${RUN_ROOT}/slo_config.json"
# LP-GUIDED: Explicit sidecar closes the client-metric/server-policy SLO gap.
SCHEDULER_METADATA="${RUN_ROOT}/scheduler_request_metadata.json"
SERVER_PID=""

mkdir -p "${RUN_ROOT}"

cleanup_server() {
  if [ -n "${SERVER_PID}" ] && kill -0 "${SERVER_PID}" 2>/dev/null; then
    kill "${SERVER_PID}" 2>/dev/null || true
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
  local attempt="0"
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

run_client() {
  local trace="$1"
  local output="$2"
  local send_priority="$3"
  local closed_loop="$4"
  local use_slo_config="$5"
  local args
  args=(
    "${PYTHON_BIN}" "${SCRIPT_DIR}/run_trace.py"
    --trace "${trace}"
    --output "${output}"
    --base-url "http://${HOST}:${PORT}"
    --model "${SERVED_MODEL_NAME}"
    --timeout-s 300
  )
  if [ "${send_priority}" = "1" ]; then
    args+=(--send-priority)
  fi
  if [ "${closed_loop}" = "1" ]; then
    args+=(--closed-loop)
  fi
  if [ "${use_slo_config}" = "1" ]; then
    args+=(--slo-config "${SLO_CONFIG}")
  fi
  "${args[@]}"
}

run_variant() {
  local repeat="$1"
  local label="$2"
  local scheduler="$3"
  local scheduling_policy="$4"
  local send_priority="$5"
  local calibrate_here="$6"
  local variant_dir="${RUN_ROOT}/${repeat}/${label}"
  local scheduler_log="${variant_dir}/scheduler_iter.jsonl"

  mkdir -p "${variant_dir}"
  if [ "${label}" = "lp_guided" ] && [ "${ENABLE_LP_GUIDED_LOG:-${ENABLE_PRICED_LOG:-0}}" = "1" ]; then
    # PROTOTYPE-PRICING: Per-tick NFS JSONL is opt-in diagnostic work, never a
    # hidden burden applied only to the priced performance measurement.
    export SCHEDULER_POLICIES_ITER_LOG="${scheduler_log}"
  else
    unset SCHEDULER_POLICIES_ITER_LOG
  fi
  export SCHEDULER_POLICIES_REQUEST_METADATA="${SCHEDULER_METADATA}"

  bash "${REPO_ROOT}/scripts/serve.sh" \
    --scheduler "${scheduler}" \
    --model "${MODEL}" \
    --served-model-name "${SERVED_MODEL_NAME}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --max-model-len "${MAX_MODEL_LEN}" \
    --max-num-batched-tokens 512 \
    --max-num-seqs 8 \
    --gpu-memory-utilization 0.70 \
    -- \
    --scheduling-policy "${scheduling_policy}" \
    --disable-log-stats \
    --seed 0 > "${variant_dir}/server.log" 2>&1 &
  SERVER_PID="$!"
  echo "${SERVER_PID}" > "${variant_dir}/server.pid"

  if ! wait_for_server; then
    echo "ERROR: ${repeat}/${label} server did not become healthy" >&2
    tail -n 100 "${variant_dir}/server.log" >&2
    cleanup_server
    return 1
  fi

  # PROTOTYPE-PRICING: Warm up an actual eight-request batch, not one request.
  if ! run_client "${WARMUP_TRACE}" "${variant_dir}/warmup_client.jsonl" "0" "0" "0" \
    > "${variant_dir}/warmup_client.log" 2>&1; then
    echo "ERROR: ${repeat}/${label} batch warmup failed" >&2
    cleanup_server
    return 1
  fi

  if [ "${calibrate_here}" = "1" ]; then
    # PROTOTYPE-PRICING: Calibrate once on native FCFS, closed-loop and without
    # price. Re-warm afterward so measured FCFS begins from the common state.
    if ! run_client "${CALIBRATION_TRACE}" "${RUN_ROOT}/calibration_client.jsonl" "0" "1" "0" \
      > "${RUN_ROOT}/calibration_client.log" 2>&1; then
      echo "ERROR: class SLO calibration failed" >&2
      cleanup_server
      return 1
    fi
    if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/calibrate_slos.py" \
      --input "${RUN_ROOT}/calibration_client.jsonl" \
      --output "${SLO_CONFIG}" > "${RUN_ROOT}/calibration.log" 2>&1; then
      echo "ERROR: SLO derivation failed" >&2
      cleanup_server
      return 1
    fi
    if ! "${PYTHON_BIN}" "${SCRIPT_DIR}/build_scheduler_metadata.py" \
      --trace "${MIXED_TRACE}" \
      --slo-config "${SLO_CONFIG}" \
      --output "${SCHEDULER_METADATA}" > "${RUN_ROOT}/scheduler_metadata.log" 2>&1; then
      echo "ERROR: scheduler metadata build failed" >&2
      cleanup_server
      return 1
    fi
    run_client "${WARMUP_TRACE}" "${variant_dir}/post_calibration_warmup.jsonl" "0" "0" "0" \
      > "${variant_dir}/post_calibration_warmup.log" 2>&1 || return 1
  fi

  if [ ! -f "${SLO_CONFIG}" ]; then
    echo "ERROR: missing calibrated SLO config ${SLO_CONFIG}" >&2
    cleanup_server
    return 1
  fi

  # PROTOTYPE-PRICING: Exclude startup/warmup/calibration scheduler records.
  if [ -f "${scheduler_log}" ]; then
    truncate -s 0 "${scheduler_log}"
  fi

  run_client "${MIXED_TRACE}" "${variant_dir}/client.jsonl" "${send_priority}" "0" "1" \
    > "${variant_dir}/client.log" 2>&1
  local client_rc="$?"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/analyze_trace.py" \
    --input "${variant_dir}/client.jsonl" \
    --output "${variant_dir}/summary.json" \
    > "${variant_dir}/summary.log" 2>&1
  local analysis_rc="$?"
  "${PYTHON_BIN}" "${SCRIPT_DIR}/analyze_scheduler_log.py" \
    --input "${scheduler_log}" \
    --output "${variant_dir}/scheduler_summary.json" \
    > "${variant_dir}/scheduler_summary.log" 2>&1
  local scheduler_analysis_rc="$?"

  cleanup_server
  if [ "${client_rc}" != "0" ] || [ "${analysis_rc}" != "0" ] || [ "${scheduler_analysis_rc}" != "0" ]; then
    echo "ERROR: ${repeat}/${label} failed client=${client_rc} analysis=${analysis_rc} scheduler_analysis=${scheduler_analysis_rc}" >&2
    return 1
  fi
  echo "completed=${repeat}/${label}"
  return 0
}

"${PYTHON_BIN}" "${SCRIPT_DIR}/make_trace.py" \
  --kind mixed --seed "${TRACE_SEED}" --arrival-rate "${ARRIVAL_RATE}" \
  --burstiness "${BURSTINESS}" --size-profile "${SIZE_PROFILE}" \
  --tier-mode "${TIER_MODE}" --arrival-process "${ARRIVAL_PROCESS}" \
  --phase-multipliers "${PHASE_MULTIPLIERS}" \
  --premium-probability "${PREMIUM_PROBABILITY}" \
  --num-requests "${NUM_REQUESTS}" --output "${MIXED_TRACE}" || exit 1
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_trace.py" \
  --kind calibration --size-profile "${SIZE_PROFILE}" \
  --calibration-repetitions 3 --output "${CALIBRATION_TRACE}" || exit 1
"${PYTHON_BIN}" "${SCRIPT_DIR}/make_trace.py" \
  --kind warmup --size-profile "${SIZE_PROFILE}" \
  --output "${WARMUP_TRACE}" || exit 1

{
  if [ "${TIER_MODE}" = "random" ]; then
    echo "change_marker=PAPER-ALIGNED-WORKLOAD:${SIZE_PROFILE}"
  else
    echo "change_marker=REALISTIC-WORKLOAD:${SIZE_PROFILE}"
  fi
  echo "run_root=${RUN_ROOT}"
  echo "hostname=$(hostname -s)"
  echo "slurm_job_id=${SLURM_JOB_ID:-}"
  echo "model=${MODEL}"
  # REALISTIC-WORKLOAD: Persist both length and arrival assumptions.
  echo "size_profile=${SIZE_PROFILE}"
  echo "max_model_len=${MAX_MODEL_LEN}"
  echo "arrival_burstiness=${BURSTINESS}"
  # PAPER-ALIGNED-WORKLOAD: Persist label/timing assumptions with every run.
  echo "tier_mode=${TIER_MODE}"
  echo "arrival_process=${ARRIVAL_PROCESS}"
  echo "phase_multipliers=${PHASE_MULTIPLIERS}"
  echo "premium_probability=${PREMIUM_PROBABILITY}"
  echo "size_class_count=${SIZE_CLASS_COUNT}"
  echo "requests_per_variant=${REQUESTS_PER_VARIANT}"
  echo "trace_seed=${TRACE_SEED}"
  echo "arrival_rate_req_per_s=${ARRIVAL_RATE}"
  echo "max_num_seqs=8"
  echo "max_num_batched_tokens=512"
  echo "repeat_1_order=fcfs,strict_priority,lp_guided"
  echo "repeat_2_order=lp_guided,strict_priority,fcfs"
  echo "lp_guided_iteration_logging=${ENABLE_LP_GUIDED_LOG:-${ENABLE_PRICED_LOG:-0}}"
  "${PYTHON_BIN}" --version
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
} > "${RUN_ROOT}/environment.txt" 2>&1

# LP-GUIDED: A separately completed compatibility gate may be reused by a
# follow-up smoke/performance job. The default remains to run tests in-job.
if [ "${RUN_TARGETED_TESTS:-1}" = "1" ]; then
  "${PYTHON_BIN}" -m pytest -q \
    tests/test_primal_lp_solver.py \
    tests/test_primal_lp_extraction.py \
    tests/test_primal_lp_dry_run.py \
    tests/test_primal_lp_prototype.py \
    tests/test_primal_lp_guided.py \
    tests/test_weighted_mixed_arrivals.py \
    > "${RUN_ROOT}/pytest.log" 2>&1
  test_rc="$?"
  if [ "${test_rc}" != "0" ]; then
    echo "ERROR: targeted tests failed; see ${RUN_ROOT}/pytest.log" >&2
    exit "${test_rc}"
  fi
else
  echo "targeted_tests=reused_external_gate" > "${RUN_ROOT}/pytest.log"
fi

# PROTOTYPE-PRICING: Counterbalance order to expose startup/order noise.
run_variant "repeat_1" "fcfs" "default" "fcfs" "0" "1" || exit 1
run_variant "repeat_1" "strict_priority" "default" "priority" "1" "0" || exit 1
run_variant "repeat_1" "lp_guided" "primal_lp_guided" "priority" "1" "0" || exit 1
run_variant "repeat_2" "lp_guided" "primal_lp_guided" "priority" "1" "0" || exit 1
run_variant "repeat_2" "strict_priority" "default" "priority" "1" "0" || exit 1
run_variant "repeat_2" "fcfs" "default" "fcfs" "0" "0" || exit 1

"${PYTHON_BIN}" "${SCRIPT_DIR}/aggregate_variants.py" \
  --run-root "${RUN_ROOT}" \
  --output "${RUN_ROOT}/aggregate.json" \
  > "${RUN_ROOT}/aggregate.log" 2>&1 || exit 1

echo "continuous_batch_completed=${RUN_ROOT}"
