#!/usr/bin/env bash

# BENCHMARK-V2: Mechanism benchmark for the project's meaningful scenario:
# mixed-value users, heterogeneous exact request lengths, and a low->high->
# recovery load transition. It reuses the fair counterbalanced runner.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# BENCHMARK-V2: The first BurstGPT conversation window naturally covers all
# six calibrated execution shapes. The separated-window pool is retained as a
# source-robustness workload, but is too short-answer-heavy for the main
# mechanism test.
export SIZE_PROFILE="${SIZE_PROFILE:-burstgpt_conversation_896_sample_v1}"
# BENCHMARK-V2: A measured FCFS replay of this exact conversation mix drained
# at 2.97--3.07 req/s on A16. Center the dynamic trace on 3 req/s instead of
# reusing the much shorter-request profile's 7 req/s setting.
export ARRIVAL_RATE="${ARRIVAL_RATE:-3.0}"
export ARRIVAL_PROCESS="phased_poisson"
# BENCHMARK-V2: Recovery must fall below the observed ~3 req/s saturation knee
# for this longer conversation mix so overload backlog can actually drain.
export PHASE_MULTIPLIERS="${PHASE_MULTIPLIERS:-0.6,1.5,0.5}"
export TIER_MODE="random"
export PREMIUM_PROBABILITY="${PREMIUM_PROBABILITY:-0.5}"
export NUM_REQUESTS="${NUM_REQUESTS:-256}"
export TRACE_SEED="${TRACE_SEED:-20260721}"

bash "${SCRIPT_DIR}/run_unity_continuous_batch.sh" "$1"
