# META-RAG

Code for **META-RAG: Clinically Grounded Evidence Selection for Medical Retrieval-Augmented Generation**.

META-RAG is a training-free evidence selection framework for medical retrieval-augmented generation. Instead of ranking biomedical articles only by topical similarity, META-RAG estimates evidence reliability, claim-level disagreement, and patient-grounded extrapolability before passing selected evidence to the generator.

## Repository Contents

- `Meta_clinical_qwen/`: main scripts for PubMed retrieval, evidence scoring, evidence selection, generation, and evaluation in the Qwen-based experiments.
- `meta_evidence_analysis.py`: publication-year and publication-type analysis for retrieved and selected evidence.
- `quality_rerank_experiment.py`: evidence-quality reranking analysis.
- `strict_selected_evidence_experiments.py`: controlled writer experiments using selected evidence.
- `recompute_fig6_blind_llm_judge.py`: blinded evidence-answer support evaluation used for Fig. 6.
- `run_*.sh`: Slurm launch scripts used in the original HPC experiments.

## Environment

Install the main Python dependencies with:

```bash
pip install -r requirements.txt
```

The original experiments used local/HPC model paths and Slurm scripts. Before reuse, update model paths, data paths, and output paths in the corresponding scripts.

## Data and Models

Large datasets, model checkpoints, FAISS indexes, and generated result files are not included in this code snapshot. Public benchmark datasets and PubMed-derived evidence should be prepared separately according to the paper.

## Citation

The citation will be added after publication.
