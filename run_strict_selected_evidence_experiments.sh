#!/bin/bash
#SBATCH -J META-STRICT
#SBATCH -o META-STRICT.out
#SBATCH -e META-STRICT.err
#SBATCH -p compute
#SBATCH -N 1
#SBATCH -t 02:00:00
#SBATCH --mem 24000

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
    echo "=== strict analysis: $d ==="
    python3 strict_selected_evidence_experiments.py \
      --base_dir "$d" \
      --out_dir "$d/strict_analysis_outputs" \
      --topk 5
  fi
done

echo "[Done] strict selected-evidence experiments complete"
