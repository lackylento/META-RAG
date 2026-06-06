#!/bin/bash
#SBATCH -J QWEN-V6
#SBATCH -o QWEN-V6.out
#SBATCH -e QWEN-V6.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 30:00:00
#SBATCH --mem 80000
#SBATCH --gres=gpu:a100-sxm4-80gb:1

source ~/.bashrc
cd /home/mzsun/META/Meta_clinical_qwen

python3 retrieval_layer4_case_relation_v6.py
python3 meta_relation_v6_select.py

INPUT_PATH=llama_evidence_E_processed_relation_v6.jsonl \
OUT_TMP='llama_rag_generation_relation_v6_concise_evidence_{}.jsonl' \
MAX_EVID=5 \
MAX_OUT_TOKENS=256 \
MAX_QUERY_CHARS=5200 \
MAX_EVIDENCE_CHARS=800 \
BATCH_SIZE=32 \
python3 retrieval_gen_relation_v5_concise.py
