#!/bin/bash
#SBATCH -J Q14-MCQ-D34
#SBATCH -o Q14-MCQ-D34.out
#SBATCH -e Q14-MCQ-D34.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 24:00:00
#SBATCH --mem 80000
#SBATCH --gres=gpu:a100-sxm4-80gb:1

source ~/.bashrc
cd /home/mzsun/META

MODEL_NAME=/home/mzsun/pico/qwen14 \
INPUT_FILE=llama_evidence_E_processed_mmlu2.jsonl \
OUT_TEMPLATE=qwen14_meta_mcq_d{}.jsonl \
EVIDENCE_NUMS=3,4 \
MAX_SAMPLES=0 \
BATCH_SIZE=16 \
MAX_MODEL_LEN=4096 \
MAX_NEW_TOKENS=64 \
TEMPERATURE=0.0 \
python3 run_qwen14_mcq_d12.py
