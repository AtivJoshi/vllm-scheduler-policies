#!/usr/bin/env bash

# PROTOTYPE-PRICING: One-A16 allocation for the counterbalanced real-vLLM run.
#SBATCH --job-name=vllm-priced-cbatch
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:40:00
#SBATCH --output=/home/atjoshi_umass_edu/vllm-sched/results/weighted_cbatch_%j.log

source /etc/profile
cd /home/atjoshi_umass_edu/vllm-sched/vllm-scheduler-policies || exit 1
bash experiments/weighted_mixed_arrivals/scripts/run_unity_continuous_batch.sh
