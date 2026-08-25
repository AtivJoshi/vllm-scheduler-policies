#!/usr/bin/env bash

# LP-GUIDED: Short compatibility gate before the real continuous-batch run.
#SBATCH --job-name=lp-guided-tests
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=12G
#SBATCH --time=00:12:00
#SBATCH --output=/home/atjoshi_umass_edu/vllm-sched/results/lp_guided_tests_%j.log

source /etc/profile
cd /home/atjoshi_umass_edu/vllm-sched/vllm-scheduler-policies || exit 1
source scripts/unity_cuda_13_1_env.sh || exit 1
source /home/atjoshi_umass_edu/vllm-sched/.venv/bin/activate || exit 1

python -m pytest -q \
  tests/test_primal_lp_solver.py \
  tests/test_primal_lp_extraction.py \
  tests/test_primal_lp_dry_run.py \
  tests/test_primal_lp_prototype.py \
  tests/test_primal_lp_guided.py \
  tests/test_weighted_mixed_arrivals.py
