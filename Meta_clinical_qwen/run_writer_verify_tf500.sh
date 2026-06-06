#!/bin/bash
#SBATCH -J WRITER500
#SBATCH -o WRITER500.out
#SBATCH -e WRITER500.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --mem 80000
#SBATCH --gres=gpu:nvidia_rtx_a6000:1

source ~/.bashrc
export TRANSFORMERS_NO_TF=1
export TF_CPP_MIN_LOG_LEVEL=3

cd /home/mzsun/META/Meta_clinical_qwen

VARIANT=verify EVID_K=2 TEMPERATURE=0.0 TOP_P=1.0 \
OUT_PATH=llama_rag_generation_writer_verify_k2_t0_tf500.jsonl \
BACKEND=transformers MODEL_DTYPE=float16 MAX_CASES=500 BATCH_SIZE=1 MAX_OUT_TOKENS=128 \
python3 retrieval_gen_writer_sweep.py
