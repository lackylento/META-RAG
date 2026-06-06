#!/bin/bash
#SBATCH -J meta_quality_rerank
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -n 1
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -o /home/mzsun/META/meta_quality_rerank_%j.out
#SBATCH -e /home/mzsun/META/meta_quality_rerank_%j.err

set -euo pipefail

cd /home/mzsun/META
python quality_rerank_experiment.py --root /home/mzsun/META --topk 5
