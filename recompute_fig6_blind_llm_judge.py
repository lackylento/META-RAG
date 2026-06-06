#!/usr/bin/env python3
"""Blind LLM judge for evidence-to-gold-answer support.

The judge sees only selected evidence and the gold answer/option. It does not
use method names, evidence metadata, publication type, reliability, or
extrapolability fields.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
from pathlib import Path
from statistics import mean

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_DIRS = [
    ("Llama-3-8B", "Meta_clinical"),
    ("Qwen2.5-3B", "Meta_clinical_qwen32"),
    ("Qwen2.5-7B", "Meta_clinical_qwen"),
    ("Qwen2.5-14B", "Meta_clinical_qwen14"),
    ("Mistral-7B", "Meta_clinical_Mistral"),
    ("DeepSeek-Llama-8B", "Meta_clinical_Deep"),
]

METHOD_FILES = [
    ("Sim-Evi", "llama_generation_evidence_base2_mmlu_{k}.jsonl", "retrieved_info"),
    ("Self-Evi", "llama_generation_evidence_base3_mmlu_{k}.jsonl", "retrieved_info"),
    ("META-RAG", "llama_rag_generation_evidence_{k}.jsonl", "used_evidences"),
]

D5_RELATION_V6_MODEL_DIRS = [
    ("Qwen2.5-7B", "Meta_clinical_qwen"),
]

D5_RELATION_V6_METHOD_FILES = [
    ("Ran-Evi", "llama_evidence_processed_level_mmlu2.jsonl", "retrieved_info"),
    ("Sim-Evi", "llama_generation_evidence_base2_mmlu_{k}.jsonl", "retrieved_info"),
    ("META-RAG-v6", "llama_rag_generation_relation_v6_concise_evidence_{k}.jsonl", "used_evidences"),
]

D5_ALL_METHOD_FILES = [
    ("Sim-Evi", "llama_generation_evidence_base2_mmlu_{k}.jsonl", "retrieved_info"),
    ("Self-Evi-level", "llama_evidence_processed_level_mmlu2.jsonl", "retrieved_info"),
    ("META-RAG-selected", "llama_evidence_E_processed_mmlu2.jsonl", "retrieved_info"),
    ("META-RAG-v6", "llama_rag_generation_relation_v6_concise_evidence_{k}.jsonl", "used_evidences"),
]

SYSTEM_PROMPT = """You are a blinded clinical evidence evaluator.

Your task is to judge whether the provided evidence would help a model answer the clinical question with the gold answer.
Do not judge publication quality. Do not infer from the method name. Use only the evidence text and the gold answer.

Return exactly one integer:
0 = unrelated, misleading, or contradicts the gold answer
1 = same broad clinical topic but little help for the gold answer
2 = partially helpful: contains a relevant condition, intervention, mechanism, or outcome
3 = strongly helpful: directly matches the gold answer's key clinical rationale
"""


def evidence_text(evidence: dict | str) -> str:
    if isinstance(evidence, str):
        return evidence
    parts = []
    for key in ("article_title", "abstract_text", "mesh_headings"):
        value = evidence.get(key)
        if isinstance(value, list):
            parts.extend(str(x) for x in value)
        elif value is not None:
            parts.append(str(value))
    return " ".join(parts)


def select_evidences(record: dict, key: str, k: int, method: str = "", case_index: int = 0, seed: int = 42) -> list[dict | str]:
    evidences = record.get(key) or []
    if not isinstance(evidences, list):
        return []
    if method == "Ran-Evi":
        rng = random.Random(seed + case_index * 1009 + k * 9173)
        if len(evidences) <= k:
            return list(evidences)
        idxs = sorted(rng.sample(range(len(evidences)), k))
        return [evidences[i] for i in idxs]
    return evidences[:k]


def read_jsonl(path: Path, max_samples: int | None) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            records.append(json.loads(line))
            if max_samples and len(records) >= max_samples:
                break
    return records


def gold_text(record: dict) -> str:
    return str(record.get("gold_answer") or record.get("goldoption") or record.get("answer") or "")


def build_prompt(tokenizer, question: str, evidence: str, gold: str, max_evidence_chars: int, max_question_chars: int) -> str:
    question = re.sub(r"\s+", " ", question).strip()[:max_question_chars]
    evidence = re.sub(r"\s+", " ", evidence).strip()[:max_evidence_chars]
    gold = re.sub(r"\s+", " ", gold).strip()
    user = f"""Clinical question:
{question}

Evidence:
{evidence}

Gold answer:
{gold}

Score:"""
    return tokenizer.apply_chat_template(
        [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def parse_score(text: str) -> int | None:
    match = re.search(r"\b([0-3])\b", text.strip())
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", default="/home/mzsun/META")
    parser.add_argument("--judge-model", default=os.environ.get("VLLM_MODEL", "/home/mzsun/pico/qwen3"))
    parser.add_argument("--k", type=int, default=1)
    parser.add_argument("--max-samples", type=int, default=100)
    parser.add_argument("--max-question-chars", type=int, default=1600)
    parser.add_argument("--max-evidence-chars", type=int, default=3000)
    parser.add_argument("--random-seed", type=int, default=42)
    parser.add_argument("--out", default="fig6_blind_llm_judge.csv")
    parser.add_argument("--detail-out", default="fig6_blind_llm_judge_detail.csv")
    parser.add_argument("--mode", choices=["default", "d5_relation_v6", "d5_all"], default="default")
    args = parser.parse_args()

    root = Path(args.root)
    tokenizer = AutoTokenizer.from_pretrained(args.judge_model, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({"pad_token": tokenizer.eos_token})
    llm = LLM(model=args.judge_model, max_model_len=8192)
    sampling = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8, seed=42)

    prompts = []
    metas = []
    if args.mode == "d5_relation_v6":
        model_dirs = D5_RELATION_V6_MODEL_DIRS
        method_files = D5_RELATION_V6_METHOD_FILES
    elif args.mode == "d5_all":
        model_dirs = MODEL_DIRS
        method_files = D5_ALL_METHOD_FILES
    else:
        model_dirs = MODEL_DIRS
        method_files = METHOD_FILES
    for model, dirname in model_dirs:
        model_dir = root / dirname
        for method, template, evidence_key in method_files:
            path = model_dir / template.format(k=args.k)
            if not path.exists():
                print(f"skip missing {path}")
                continue
            for idx, record in enumerate(read_jsonl(path, args.max_samples or None)):
                evidences = select_evidences(record, evidence_key, args.k, method, idx, args.random_seed)
                evidence = " ".join(evidence_text(item) for item in evidences)
                gold = gold_text(record)
                question = str(record.get("question") or "")
                prompts.append(build_prompt(tokenizer, question, evidence, gold, args.max_evidence_chars, args.max_question_chars))
                metas.append({
                    "model": model,
                    "dir": dirname,
                    "method": method,
                    "k": args.k,
                    "case_index": idx,
                    "n_evidence": len(evidences),
                    "gold": gold,
                })

    outputs = llm.generate(prompts, sampling)
    detail_rows = []
    by_group: dict[tuple[str, str, str, int], list[int]] = {}
    parse_fail = 0
    for meta, out in zip(metas, outputs):
        raw = out.outputs[0].text.strip()
        score = parse_score(raw)
        if score is None:
            parse_fail += 1
            score = 0
        key = (meta["model"], meta["dir"], meta["method"], meta["k"])
        by_group.setdefault(key, []).append(score)
        detail_rows.append({
            **{k: v for k, v in meta.items() if k != "gold"},
            "judge_score": score,
            "raw_output": raw,
        })

    summary_rows = []
    for (model, dirname, method, k), scores in by_group.items():
        row = {
            "model": model,
            "dir": dirname,
            "method": method,
            "k": k,
            "n": len(scores),
            "mean_score": mean(scores),
            "support_rate_2plus": mean(1.0 if score >= 2 else 0.0 for score in scores),
            "direct_rate_3": mean(1.0 if score == 3 else 0.0 for score in scores),
            "parse_fail": parse_fail,
        }
        summary_rows.append(row)
        print(
            f"{model:18s} {method:8s} mean={row['mean_score']:.3f} "
            f"2+={row['support_rate_2plus']:.3f} 3={row['direct_rate_3']:.3f}"
        )

    fields = ["model", "dir", "method", "k", "n", "mean_score", "support_rate_2plus", "direct_rate_3", "parse_fail"]
    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(summary_rows)

    detail_fields = ["model", "dir", "method", "k", "case_index", "n_evidence", "judge_score", "raw_output"]
    with open(args.detail_out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=detail_fields)
        writer.writeheader()
        writer.writerows(detail_rows)

    print(f"parse_fail={parse_fail}")
    print(f"wrote {args.out} and {args.detail_out}")


if __name__ == "__main__":
    main()
