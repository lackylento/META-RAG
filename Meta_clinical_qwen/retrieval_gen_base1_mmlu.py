# -*- coding: utf-8 -*-
"""
baseline1 -> OpenQA version (vLLM batch)
- Only temperature=0.5 by default (can override via env TEMPERATURES)
- Long answer generation (MAX_NEW_TOKENS default 256)
- Keep output schema (answer/goldoption/first_option/correct/options/retrieved_info/temperature)
- first_option kept but set to "N/A", correct set to 0 (evaluation handled elsewhere)
- Fix prompt-length overflow using vLLM tokenizer truncation with safety margin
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
OUT_JSONL_TEMPLATE = os.environ.get("OUT_JSONL_TEMPLATE", "llama_generation_base1_final3_temp{}.jsonl")
OUT_PNG = os.environ.get("OUT_PNG", "openqa_length_vs_temperature_base1.png")

MAX_QUERIES = int(os.environ.get("MAX_QUERIES", "2000"))
TOP_EVID = int(os.environ.get("TOP_EVID", "3"))

# baseline1: only use temp=0.5 by default
# You can override: export TEMPERATURES="0.3,0.5,0.7"
TEMPERATURES_ENV = os.environ.get("TEMPERATURES", "0.5")
TEMPERATURES = [float(x.strip()) for x in TEMPERATURES_ENV.split(",") if x.strip()]

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))

# long answer generation
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))

# safety margin to avoid off-by-one and leave room for new tokens
# recommended >= MAX_NEW_TOKENS + 64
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
    print("Loading HF tokenizer (for compatibility only)...")
    hf_tok = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    hf_tok.model_max_length = MAX_MODEL_LEN
    if hf_tok.pad_token is None:
        hf_tok.add_special_tokens({"pad_token": hf_tok.eos_token})

    print("Loading vLLM LLM...")
    llm = LLM(model=model_name, max_model_len=MAX_MODEL_LEN, dtype="bfloat16")
    vtok = llm.get_tokenizer()  # authoritative tokenizer for prompt length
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
def build_prompt_openqa(query: str, context: str) -> str:
    # 强制 OpenQA：不输出字母，不输出选项，只输出答案文本
    system = (
        "You are a professional doctor. "
        "This is an open-domain clinical question answering task. "
        "Use the provided context if helpful, but you may also rely on general medical knowledge. "
        "Write a complete answer in 3-8 sentences. "
        "Do NOT output choice letters (A-E). Do NOT list options. "
        "Return only the final answer text."
    )
    return (
        f"{system}\n\n"
        f"Question:\n{query}\n\n"
        f"Context:\n{context}\n\n"
        f"Final answer:"
    )


def parse_answer_text(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    # remove common echoed prefixes
    t = re.sub(r"^\s*(final answer:)\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(answer:)\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


# ==============================
# Generation
# ==============================
def vllm_batch_generate(prompts: List[str], llm, temperature: float, max_tokens: int) -> List[str]:
    params = SamplingParams(
        temperature=temperature,
        top_p=0.95,
        top_k=50,
        max_tokens=max_tokens,
        # IMPORTANT: don't stop on "\n", otherwise answers get truncated to one line
        # stop=None (default)
    )
    outs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outs]


# ==============================
# Main
# ==============================
def main():
    hf_tok, llm, vtok = load_vllm(MODEL_NAME)
    data = read_jsonl(INPUT_FILE)[:MAX_QUERIES]

    avg_lengths = []

    for temp in TEMPERATURES:
        print(f"\n=== baseline1 OpenQA | temperature={temp} | top_evid={TOP_EVID} ===")

        metas = []   # store original fields for output
        prompts: List[str] = []

        for ev in data:
            q = (ev.get("question") or "").strip()
            options = ev.get("options", [])  # keep in output schema (even if unused)
            gold = ev.get("answer", "")      # keep in output schema (goldoption)
            infos = ev.get("retrieved_info", []) or []

            # context from top evidences
            context = "\n\n".join(
                [f"Evidence {i+1}:\n{extract_abstract(x)}" for i, x in enumerate(infos[:TOP_EVID])]
            )
            p = build_prompt_openqa(q, context)
            p = truncate_prompt_vtok(p, vtok, MAX_MODEL_LEN, RESERVED_TOKENS)

            prompts.append(p)
            metas.append((q, options, gold, infos[:TOP_EVID]))

        # batch generate
        raw_outputs: List[str] = []
        for i in range(0, len(prompts), BATCH_SIZE):
            raw_outputs.extend(
                vllm_batch_generate(prompts[i:i + BATCH_SIZE], llm, temperature=temp, max_tokens=MAX_NEW_TOKENS)
            )

        # write results (keep schema)
        out_path = OUT_JSONL_TEMPLATE.format(temp)
        lengths = []

        with open(out_path, "w", encoding="utf-8") as f:
            for (q, options, gold, used_infos), raw_text in zip(metas, raw_outputs):
                pred_text = parse_answer_text(raw_text)
                lengths.append(len(pred_text.split()))

                rec = {
                    "question": q,
                    "answer": pred_text,          # ✅ now stores OpenQA answer text
                    "options": options,           # keep (may be empty)
                    "goldoption": gold,           # keep
                    "first_option": "N/A",        # keep but not used
                    "correct": 0,                 # keep but not used
                    "retrieved_info": used_infos, # keep
                    "temperature": temp,          # keep
                    "task": "openqa",             # minor add; if你不想加可删
                }
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        avg_len = float(sum(lengths) / max(1, len(lengths)))
        avg_lengths.append(avg_len)
        print(f"Saved: {out_path} | avg_word_len={avg_len:.1f}")

    # optional plot: average length vs temperature
    try:
        plt.figure()
        plt.plot(TEMPERATURES, avg_lengths, marker="o")
        plt.title("Avg Answer Length vs Temperature (baseline1 OpenQA)")
        plt.xlabel("Temperature")
        plt.ylabel("Avg word count")
        plt.grid(True)
        plt.savefig(OUT_PNG)
        print(f"Plot saved: {OUT_PNG}")
    except Exception as e:
        print(f"[WARN] plot failed: {e}")


if __name__ == "__main__":
    main()
