#!/usr/bin/env bash
# Shared helpers for Phase 8 scheduler-swapping launchers.
# Intentionally avoids "set -euo pipefail" for interactive Unity stability.

phase8_script_dir() {
  cd "$(dirname "${BASH_SOURCE[0]}")" && pwd
}

phase8_package_root() {
  cd "$(phase8_script_dir)/.." && pwd
}

phase8_workspace_root() {
  cd "$(phase8_package_root)/.." && pwd
}

phase8_bootstrap_env() {
  local ws
  ws="${VLLM_SCHED_WORKSPACE:-$(phase8_workspace_root)}"

  if [ -f "${ws}/vllm-scheduler-policies/scripts/unity_cuda_13_1_env.sh" ]; then
    source "${ws}/vllm-scheduler-policies/scripts/unity_cuda_13_1_env.sh"
  fi

  if [ -f "${ws}/.venv/bin/activate" ]; then
    source "${ws}/.venv/bin/activate"
  fi
}

phase8_scheduler_class() {
  local scheduler
  scheduler="$1"

  case "${scheduler}" in
    default)
      return 0
      ;;
    passthrough)
      printf '%s\n' "vllm_scheduler_policies.baseline.BaselinePassthroughScheduler"
      ;;
    simple_policy_1)
      printf '%s\n' "vllm_scheduler_policies.simple_policy_1.SimplePolicy1Scheduler"
      ;;
    primal_lp_dry_run)
      printf '%s\n' "vllm_scheduler_policies.primal_lp_dry_run.PrimalLPDryRunScheduler"
      ;;
    # PROTOTYPE-ACCELERATION: Preserve vLLM's default AsyncScheduler hooks.
    primal_lp_prototype)
      printf '%s\n' "vllm_scheduler_policies.primal_lp_prototype.PrimalLPAsyncPrototypeScheduler"
      ;;
    # LP-GUIDED: Event-driven action LP with native asynchronous execution.
    primal_lp_guided)
      printf '%s\n' "vllm_scheduler_policies.primal_lp_guided.PrimalLPGuidedAsyncScheduler"
      ;;
    *)
      echo "ERROR: unknown scheduler '${scheduler}'" >&2
      echo "Known schedulers: default, passthrough, simple_policy_1, primal_lp_dry_run, primal_lp_prototype, primal_lp_guided" >&2
      return 2
      ;;
  esac
}

phase8_print_command() {
  local x
  for x in "$@"; do
    printf '%q ' "$x"
  done
  printf '\n'
}
