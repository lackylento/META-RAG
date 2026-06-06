#!/bin/bash
#SBATCH -J Q14-MMLU-BL
#SBATCH -o Q14-MMLU-BL.out
#SBATCH -e Q14-MMLU-BL.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 06:00:00
#SBATCH --mem 80000
#SBATCH --gres=gpu:a100-sxm4-80gb:1

source ~/.bashrc
cd /home/mzsun/META

MODEL_NAME=/home/mzsun/pico/qwen14 \
INPUT_FILE=llamaresult/llama_evidence_processed_level_mmlu2.jsonl \
OUT_TEMPLATE=qwen14_mmlu_wo_mcq_d{}.jsonl \
EVIDENCE_NUMS=0 \
MAX_SAMPLES=0 \
BATCH_SIZE=16 \
MAX_MODEL_LEN=4096 \
MAX_NEW_TOKENS=64 \
TEMPERATURE=0.0 \
python3 run_qwen14_mcq_d12.py

MODEL_NAME=/home/mzsun/pico/qwen14 \
INPUT_FILE=llamaresult/llama_evidence_processed_mmlu2.jsonl \
OUT_TEMPLATE=qwen14_mmlu_sim_mcq_d{}.jsonl \
EVIDENCE_NUMS=1,2,3,4 \
MAX_SAMPLES=0 \
BATCH_SIZE=16 \
MAX_MODEL_LEN=4096 \
MAX_NEW_TOKENS=64 \
TEMPERATURE=0.0 \
python3 run_qwen14_mcq_d12.py

MODEL_NAME=/home/mzsun/pico/qwen14 \
INPUT_FILE=llamaresult/llama_evidence_En_processed_mmlu_base3.jsonl \
OUT_TEMPLATE=qwen14_mmlu_self_mcq_d{}.jsonl \
EVIDENCE_NUMS=1,2,3,4 \
MAX_SAMPLES=0 \
BATCH_SIZE=16 \
MAX_MODEL_LEN=4096 \
MAX_NEW_TOKENS=64 \
TEMPERATURE=0.0 \
python3 run_qwen14_mcq_d12.py
