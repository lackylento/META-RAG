# -*- coding: utf-8 -*-
"""
baseline2 -> OpenQA version (vLLM batch)
- sweep evidence_k = 1..5
- long answer generation (MAX_NEW_TOKENS default 256)
- keep output schema close to your baseline2:
  question / answer / goldoption / first_option / correct / retrieved_info / retrieved_evidence_k / temperature
- first_option kept but set to "N/A", correct set to 0 (evaluation handled elsewhere)
- fix prompt-length overflow using vLLM tokenizer truncation with safety margin
"""

import os
import json
import re
from typing import List, Dict, Any, Tuple, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


# ==============================
# Config (env-overridable)
# ==============================
MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")

INPUT_FILE = os.environ.get("INPUT_FILE", "llama_evidence_processed_final3.jsonl")
OUT_TEMPLATE = os.environ.get("OUT_TEMPLATE", "llama_generation_evidence_base2_mmlu_{}.jsonl")
OUT_PNG = os.environ.get("OUT_PNG", "openqa_length_vs_evidence_num_base2.png")

MAX_QUERIES = int(os.environ.get("MAX_QUERIES", "2000"))
EVIDENCE_NUMS = [1, 2, 3, 4, 5]

TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.8"))

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))

MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))
RESERVED_TOKENS = int(os.environ.get("RESERVED_TOKENS", str(MAX_NEW_TOKENS + 64)))


# ==============================
# IO
# ==============================
def read_jsonl(path: str) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[WARN] JSONL parse error {path}:{ln}: {e}")
    print(f"Loaded {len(data)} records from {path}")
    return data


def extract_abstract(meta: Optional[Dict[str, Any]]) -> str:
    return (meta or {}).get("abstract_text", "").strip() or "Abstract not found."


# ==============================
# vLLM load + truncation
# ==============================
def load_vllm(model_name: str) -> Tuple[Any, Any, Any]:
    print("Loading HF tokenizer (compat only)...")
    hf_tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    hf_tok.model_max_length = MAX_MODEL_LEN
    if hf_tok.pad_token is None:
        hf_tok.add_special_tokens({"pad_token": hf_tok.eos_token})

    print("Loading vLLM LLM...")
    llm = LLM(model=model_name, max_model_len=MAX_MODEL_LEN, dtype="bfloat16")
    vtok = llm.get_tokenizer()
    print(f"Loaded. MAX_MODEL_LEN={MAX_MODEL_LEN}, BATCH_SIZE={BATCH_SIZE}, "
          f"MAX_NEW_TOKENS={MAX_NEW_TOKENS}, RESERVED_TOKENS={RESERVED_TOKENS}")
    return hf_tok, llm, vtok


def truncate_prompt_vtok(text: str, vtok, max_model_len: int, reserved: int) -> str:
    ids = vtok.encode(text)
    limit = max(1, max_model_len - reserved)
    if len(ids) <= limit:
        return text
    return vtok.decode(ids[:limit])


# ==============================
# OpenQA Prompt + parse
# ==============================
def build_prompt_openqa(query: str, evidences: List[str]) -> str:
    system = (
        "You are a professional doctor. "
        "This is an open-domain clinical question answering task. "
        "Use the provided evidences if helpful, but you may also rely on general medical knowledge. "
        "Write a complete answer in 3-8 sentences. "
        "Do NOT output choice letters (A-E). Do NOT list options. "
        "Return only the final answer text."
    )
    context = "\n\n".join([f"Evidence {i+1}:\n{e}" for i, e in enumerate(evidences)]) or "None."
    return (
        f"{system}\n\n"
        f"Context:\n{context}\n\n"
        f"Question:\n{query}\n\n"
        f"Final answer:"
    )


def parse_answer_text(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"^\s*(final answer:)\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(answer:)\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


# ==============================
# Generation
# ==============================
def batch_generate(prompts: List[str], llm, temperature: float, max_tokens: int) -> List[str]:
    params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        top_k=50,
        max_tokens=max_tokens,
    )
    outs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outs]


# ==============================
# Main
# ==============================
def main():
    hf_tok, llm, vtok = load_vllm(MODEL_NAME)
    data_all = read_jsonl(INPUT_FILE)

    avg_lengths = []

    for k in EVIDENCE_NUMS:
        print(f"\n=== baseline2 OpenQA | evidence_k={k} | temperature={TEMPERATURE} ===")

        # filter samples with enough evidence
        data: List[Dict[str, Any]] = []
        for ev in data_all:
            if len(data) >= MAX_QUERIES:
                break
            infos = ev.get("retrieved_info", []) or []
            if len(infos) >= k:
                data.append(ev)

        metas = []   # (q, gold, infos, options?)
        prompts: List[str] = []

        for ev in data:
            q = (ev.get("question") or "").strip()
            gold = ev.get("answer", "")  # keep as goldoption in output
            infos = (ev.get("retrieved_info", []) or [])[:k]
            options = ev.get("options", None)  # keep if exists (not required)

            evid_texts = [extract_abstract(x) for x in infos]
            p = build_prompt_openqa(q, evid_texts)
            p = truncate_prompt_vtok(p, vtok, MAX_MODEL_LEN, RESERVED_TOKENS)

            prompts.append(p)
            metas.append((q, gold, infos, options))

        # batch generate
        raw: List[str] = []
        for i in range(0, len(prompts), BATCH_SIZE):
            raw.extend(batch_generate(prompts[i:i + BATCH_SIZE], llm, TEMPERATURE, max_tokens=MAX_NEW_TOKENS))

        # write outputs (keep schema)
        out_path = OUT_TEMPLATE.format(k)
        lengths = []

        with open(out_path, "w", encoding="utf-8") as f:
            for (q, gold, infos, options), raw_text in zip(metas, raw):
                pred_text = parse_answer_text(raw_text)
                lengths.append(len(pred_text.split()))

                rec = {
                    "question": q,
                    "answer": pred_text,          # ✅ OpenQA answer
                    "goldoption": gold,           # keep
                    "first_option": "N/A",        # keep but unused
                    "correct": 0,                 # keep but unused
                    "retrieved_info": infos,      # keep
                    "retrieved_evidence_k": k,    # keep
                    "temperature": TEMPERATURE,   # keep
                    "task": "openqa",             # minor add; if你不想加可删
                }
                # keep options if existed before (avoid breaking downstream that expects it sometimes)
                if options is not None:
                    rec["options"] = options

                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        avg_len = float(sum(lengths) / max(1, len(lengths)))
        avg_lengths.append(avg_len)
        print(f"Saved: {out_path} | avg_word_len={avg_len:.1f}")

    # optional plot
    try:
        plt.figure(figsize=(8, 6))
        plt.plot(EVIDENCE_NUMS, avg_lengths, marker="o")
        plt.title("Avg Answer Length vs Evidence Num (baseline2 OpenQA)")
        plt.xlabel("Number of Evidences")
        plt.ylabel("Avg word count")
        plt.xticks(EVIDENCE_NUMS)
        plt.grid(True)
        plt.savefig(OUT_PNG)
        print(f"Plot saved: {OUT_PNG}")
    except Exception as e:
        print(f"[WARN] plot failed: {e}")


if __name__ == "__main__":
    main()
