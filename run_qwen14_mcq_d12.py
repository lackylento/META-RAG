# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen14")
INPUT_FILE = os.environ.get("INPUT_FILE", "llama_evidence_E_processed_mmlu2.jsonl")
OUT_TEMPLATE = os.environ.get("OUT_TEMPLATE", "qwen14_meta_mcq_d{}.jsonl")
EVIDENCE_NUMS = [int(x) for x in os.environ.get("EVIDENCE_NUMS", "1,2").split(",") if x.strip()]
MAX_SAMPLES = int(os.environ.get("MAX_SAMPLES", "0"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "64"))
MAX_ABSTRACT_CHARS = int(os.environ.get("MAX_ABSTRACT_CHARS", "900"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))


def load_records(path: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if MAX_SAMPLES > 0:
        rows = rows[:MAX_SAMPLES]
    return rows


def extract_abstract(meta: Dict[str, Any]) -> str:
    title = (meta or {}).get("article_title", "")
    abstract = (meta or {}).get("abstract_text", "") or "Abstract not found."
    text = f"Title: {title}\nAbstract: {abstract}".strip()
    return re.sub(r"\s+", " ", text)[:MAX_ABSTRACT_CHARS]


def option_map(options: Any) -> Dict[str, str]:
    if isinstance(options, dict):
        return {str(k).strip().upper(): str(v).strip() for k, v in options.items()}
    letters = ["A", "B", "C", "D", "E"]
    return {letters[i]: str(v).strip() for i, v in enumerate(options or []) if i < len(letters)}


def extract_letter(text: str) -> str:
    text = text or ""
    m = re.match(r"\s*(?:Answer\s*:)?\s*([A-E])\b", text, flags=re.I)
    if m:
        return m.group(1).upper()
    m = re.search(r"\b([A-E])\b", text, flags=re.I)
    return m.group(1).upper() if m else ""


def build_prompt(question: str, options: Dict[str, str], evidences: List[str]) -> str:
    opts = "\n".join(f"{k}. {v}" for k, v in options.items())
    evs = "\n\n".join(f"Evidence {i + 1}:\n{e}" for i, e in enumerate(evidences)) or "None."
    return (
        "You are a professional doctor. Choose the single best answer.\n"
        "Return the option letter first, followed by a brief rationale.\n\n"
        f"Question:\n{question}\n\n"
        f"Options:\n{opts}\n\n"
        f"Retrieved medical evidence:\n{evs}\n\n"
        "Answer:"
    )


def main() -> None:
    tok = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True, use_fast=False)
    tok.model_max_length = MAX_MODEL_LEN
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})

    llm = LLM(model=MODEL_NAME, max_model_len=MAX_MODEL_LEN, dtype="bfloat16")
    params = SamplingParams(temperature=TEMPERATURE, top_p=1.0, max_tokens=MAX_NEW_TOKENS)

    rows = load_records(INPUT_FILE)
    for k in EVIDENCE_NUMS:
        prompts: List[str] = []
        metas: List[Dict[str, Any]] = []
        for row in rows:
            q = str(row.get("question", "")).strip()
            opts = option_map(row.get("options", []))
            gold_text = str(row.get("answer", "")).strip()
            evidences = [extract_abstract(x) for x in (row.get("retrieved_info", []) or [])[:k]]
            if not q or not opts:
                continue
            prompts.append(build_prompt(q, opts, evidences))
            metas.append({"question": q, "options": opts, "goldoption": gold_text, "retrieved_evidence_k": k})

        out_rows: List[Dict[str, Any]] = []
        for start in range(0, len(prompts), BATCH_SIZE):
            outs = llm.generate(prompts[start:start + BATCH_SIZE], params)
            for meta, out in zip(metas[start:start + BATCH_SIZE], outs):
                answer = out.outputs[0].text.strip()
                letter = extract_letter(answer)
                selected = meta["options"].get(letter, "")
                correct = int(bool(letter) and selected.strip().lower() == meta["goldoption"].strip().lower())
                out_rows.append({**meta, "answer": answer, "first_option": letter, "correct": correct})

        out_path = OUT_TEMPLATE.format(k)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in out_rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        acc = sum(r["correct"] for r in out_rows) / max(1, len(out_rows))
        print(f"D={k} n={len(out_rows)} acc={acc:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
