#!/bin/bash
#SBATCH -J META-EVID-AN
#SBATCH -o META-EVID-AN.out
#SBATCH -e META-EVID-AN.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --mem 16000

source ~/.bashrc

set -euo pipefail

for d in \
  Meta_clinical \
  Meta_clinical_Deep \
  Meta_clinical_Mistral \
  Meta_clinical_qwen \
  Meta_clinical_qwen14 \
  Meta_clinical_qwen32 \
  Meta_MCQ_Deep
do
  if [ -d "$d" ]; then
    echo "=== analyzing $d ==="
    python3 meta_evidence_analysis.py \
      --base_dir "$d" \
      --out_dir "$d/analysis_outputs" \
      --sample_cases 60
  fi
done

echo "[Done] all analyses complete"
