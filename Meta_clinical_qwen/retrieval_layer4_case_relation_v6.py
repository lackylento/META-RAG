# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")
INPUT_FILE = os.environ.get("INPUT_FILE", "llama_evidence_level_reliability_mmlu2.jsonl")
OUTPUT_FILE = os.environ.get("OUTPUT_FILE", "llama_evidence_case_relation_v6_mmlu2.jsonl")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "48"))
MAX_CASE_CHARS = int(os.environ.get("MAX_CASE_CHARS", "1800"))
MAX_ABSTRACT_CHARS = int(os.environ.get("MAX_ABSTRACT_CHARS", "1300"))


def load_llm(name: str, max_len: int = 4096):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, use_fast=False)
    tok.model_max_length = max_len
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})
    return LLM(model=name, max_model_len=max_len, dtype="bfloat16")


def clean(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def build_prompt(case_question: str, ev: Dict[str, Any]) -> str:
    case = clean(case_question, MAX_CASE_CHARS)
    title = clean(ev.get("article_title", ""), 220)
    abstract = clean(ev.get("abstract_text", ""), MAX_ABSTRACT_CHARS)
    return (
        "You are labeling external medical evidence for a clinical QA RAG system.\n"
        "Judge the evidence relative to the patient case and exact question, not relative to another paper.\n"
        "Return exactly one label:\n"
        "SUPPORTS: evidence is PICO-applicable and supports the likely answer or clinical reasoning.\n"
        "CONTRADICTS: evidence is PICO-applicable but gives cautionary/opposing/inconsistent findings.\n"
        "BACKGROUND: evidence is medically related but not directly decisive for this patient/question.\n"
        "IRRELEVANT: evidence has a different population, intervention, disease, or outcome.\n\n"
        f"Patient case and question:\n{case}\n\n"
        f"Evidence title: {title}\n"
        f"Evidence abstract: {abstract}\n\n"
        "Label:"
    )


def parse_label(text: str) -> str:
    raw = re.sub(r"[^A-Za-z]", " ", str(text or "")).lower()
    if "contradict" in raw or "oppos" in raw or "caution" in raw or "inconsistent" in raw:
        return "contradicts"
    if "support" in raw or "applicable" in raw and "not" not in raw:
        return "supports"
    if "background" in raw or "related" in raw:
        return "background"
    if "irrelevant" in raw or "different" in raw or "unrelated" in raw:
        return "irrelevant"
    return "background"


def main():
    llm = load_llm(MODEL_NAME)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=8)
    rows = []
    with open(INPUT_FILE, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    with open(OUTPUT_FILE, "w", encoding="utf-8") as f_out:
        for row in tqdm(rows, desc="case-relation-v6"):
            infos = sorted(row.get("retrieved_info", []), key=lambda x: x.get("reliability_score", 0), reverse=True)
            prompts = [build_prompt(row.get("question", ""), ev) for ev in infos]
            labels: List[str] = []
            for start in range(0, len(prompts), BATCH_SIZE):
                outs = llm.generate(prompts[start:start + BATCH_SIZE], params)
                labels.extend(parse_label(out.outputs[0].text) for out in outs)
            for ev, label in zip(infos, labels):
                ev["case_relation_v6"] = label
                ev["comparison_result"] = label
            row["retrieved_info"] = infos
            f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
            f_out.flush()
    print(f"[Done] {INPUT_FILE} -> {OUTPUT_FILE}", flush=True)


if __name__ == "__main__":
    main()
