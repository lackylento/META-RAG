#!/bin/bash
#SBATCH --job-name=fig6_qwen_d15r
#SBATCH --output=/home/mzsun/META/fig6_llmjudge_qwen_d1_d5_v6_ran_%j.out
#SBATCH --error=/home/mzsun/META/fig6_llmjudge_qwen_d1_d5_v6_ran_%j.err
#SBATCH --partition=compute
#SBATCH --gres=gpu:nvidia_rtx_a6000:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --time=05:00:00

set -euo pipefail

cd /home/mzsun/META
export VLLM_MODEL=/home/mzsun/pico/qwen3

for K in 1 2 3 4 5; do
  echo "===== Running blind judge for Qwen2.5-7B relation-v6 with Ran-Evi D=${K} ====="
  python recompute_fig6_blind_llm_judge.py \
    --judge-model "$VLLM_MODEL" \
    --mode d5_relation_v6 \
    --k "$K" \
    --max-samples 0 \
    --max-question-chars 1200 \
    --max-evidence-chars 6500 \
    --random-seed 42 \
    --out "fig6_blind_llm_judge_qwen_d${K}_v6_ran.csv" \
    --detail-out "fig6_blind_llm_judge_qwen_d${K}_v6_ran_detail.csv"
done
