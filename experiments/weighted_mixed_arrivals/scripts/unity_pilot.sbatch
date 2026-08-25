#!/usr/bin/env bash

# PROTOTYPE-PRICING: Small reproducible Unity allocation for the three-way
# weighted mixed-arrival pilot. Submit from the login node with `sbatch`.
#SBATCH --job-name=vllm-priced-pilot
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=/home/atjoshi_umass_edu/vllm-sched/results/weighted_pilot_%j.log

source /etc/profile
cd /home/atjoshi_umass_edu/vllm-sched/vllm-scheduler-policies || exit 1
bash experiments/weighted_mixed_arrivals/scripts/run_unity_pilot.sh
