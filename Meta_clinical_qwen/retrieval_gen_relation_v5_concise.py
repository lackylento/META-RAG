# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from typing import Dict, List

from tqdm import tqdm
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")
INPUT_PATH = os.environ.get("INPUT_PATH", "llama_evidence_E_processed_relation_v4.jsonl")
OUT_TMP = os.environ.get("OUT_TMP", "llama_rag_generation_relation_v5_concise_evidence_{}.jsonl")
MAX_EVID = int(os.environ.get("MAX_EVID", "5"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
MAX_OUT_TOKENS = int(os.environ.get("MAX_OUT_TOKENS", "256"))
MAX_QUERY_CHARS = int(os.environ.get("MAX_QUERY_CHARS", "5200"))
MAX_EVIDENCE_CHARS = int(os.environ.get("MAX_EVIDENCE_CHARS", "800"))


def load_llm(name: str, max_len: int = 4096):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, use_fast=False)
    tok.model_max_length = max_len
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})
    return LLM(model=name, max_model_len=max_len, dtype="bfloat16")


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def evidence_text(ev: Dict) -> str:
    title = squash(ev.get("article_title", ""))[:180]
    abstract = squash(ev.get("abstract_text", ""))[:MAX_EVIDENCE_CHARS]
    role = ev.get("relation_v4_role", "")
    label = ev.get("relation_v4_label", ev.get("comparison_result", ""))
    return squash(f"Role: {role}. Relation: {label}. Title: {title}. Abstract: {abstract}")


def build_prompt(question: str, evidences: List[str]) -> str:
    q = squash(question)[:MAX_QUERY_CHARS]
    ev = "\n".join(f"[{i+1}] {e}" for i, e in enumerate(evidences)) or "None."
    return (
        "You are a clinical QA assistant. The patient case is the primary source of truth. "
        "Use external evidence only when it directly helps interpret the case. "
        "Some evidence may be heterogeneous or inapplicable; ignore evidence that does not match the patient's PICO. "
        "Answer the exact question concisely in 1-3 sentences. Do not restate the whole case. "
        "Do not mention evidence numbers unless necessary.\n\n"
        f"Question:\n{q}\n\n"
        f"External evidence:\n{ev}\n\n"
        "Concise answer:"
    )


def main():
    llm = load_llm(MODEL_NAME)
    params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_OUT_TOKENS)
    with open(INPUT_PATH, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    for k in range(1, MAX_EVID + 1):
        prompts, metas = [], []
        for rec in records:
            q = rec.get("question", "").strip()
            if not q:
                continue
            evs = [evidence_text(ev) for ev in rec.get("retrieved_info", [])[:k] if isinstance(ev, dict)]
            prompts.append(build_prompt(q, evs))
            metas.append({
                "question": q,
                "retrieved_evidence_k": k,
                "used_evidences": evs,
                "gold_answer": str(rec.get("answer", "")).strip(),
            })
        results = []
        for start in tqdm(range(0, len(prompts), BATCH_SIZE), desc=f"v5 concise k={k}"):
            outs = llm.generate(prompts[start:start+BATCH_SIZE], params)
            for meta, out in zip(metas[start:start+BATCH_SIZE], outs):
                row = dict(meta)
                row["prediction"] = out.outputs[0].text.strip()
                results.append(row)
        out_path = OUT_TMP.format(k)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[Done] k={k} {len(results)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
