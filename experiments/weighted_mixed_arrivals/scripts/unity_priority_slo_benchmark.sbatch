#!/usr/bin/env bash

# BENCHMARK-V2: Three independent samples of the dynamic multi-priority test.
#SBATCH --job-name=vllm-priority-slo-v2
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --array=0-2
#SBATCH --output=/home/atjoshi_umass_edu/vllm-sched/results/priority_slo_v2_%A_%a.log

source /etc/profile
cd /home/atjoshi_umass_edu/vllm-sched/vllm-scheduler-policies || exit 1

SEEDS=(20260721 20260722 20260723)
export TRACE_SEED="${SEEDS[${SLURM_ARRAY_TASK_ID:-0}]}"
export RUN_TARGETED_TESTS="${RUN_TARGETED_TESTS:-0}"

# BENCHMARK-V2: Array tasks can start in the same second, so the lower-level
# timestamp default is not unique enough. Keep every seed in an isolated root.
RUN_ROOT="/home/atjoshi_umass_edu/vllm-sched/results/priority_slo_v2_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}_seed_${TRACE_SEED}"
bash experiments/weighted_mixed_arrivals/scripts/run_unity_priority_slo_benchmark.sh "${RUN_ROOT}"
