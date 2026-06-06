# -*- coding: utf-8 -*-
from __future__ import annotations

import json
import os
import re
from typing import Dict, List

import torch
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer


MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")
BACKEND = os.environ.get("BACKEND", "transformers").lower()
MODEL_DTYPE = os.environ.get("MODEL_DTYPE", "bfloat16").lower()
INPUT_PATH = os.environ.get("INPUT_PATH", "llama_evidence_E_processed_relation_v6.jsonl")
OUT_TMP = os.environ.get("OUT_TMP", "llama_rag_generation_relation_v7_gated_evidence_{}.jsonl")
MAX_EVID = int(os.environ.get("MAX_EVID", "5"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "32"))
MAX_OUT_TOKENS = int(os.environ.get("MAX_OUT_TOKENS", "192"))
MAX_CASES = int(os.environ.get("MAX_CASES", "0"))
MAX_QUERY_CHARS = int(os.environ.get("MAX_QUERY_CHARS", "5600"))
MAX_EVIDENCE_CHARS = int(os.environ.get("MAX_EVIDENCE_CHARS", "700"))


def load_llm(name: str, max_len: int = 8192):
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True)
    tok.model_max_length = max_len
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})
    if BACKEND == "vllm":
        from vllm import LLM
        return tok, LLM(model=name, max_model_len=max_len)
    dtype = torch.float16 if MODEL_DTYPE in {"fp16", "float16"} else torch.bfloat16
    model = AutoModelForCausalLM.from_pretrained(
        name,
        torch_dtype=dtype if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        trust_remote_code=True,
    )
    model.eval()
    return tok, model


@torch.inference_mode()
def generate_transformers(tok, model, prompts: List[str], temperature: float, top_p: float, max_new_tokens: int) -> List[str]:
    tok.padding_side = "left"
    batch = tok(prompts, return_tensors="pt", padding=True, truncation=True, max_length=tok.model_max_length)
    batch = {k: v.to(model.device) for k, v in batch.items()}
    do_sample = temperature > 0
    out = model.generate(
        **batch,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature if do_sample else None,
        top_p=top_p if do_sample else None,
        pad_token_id=tok.pad_token_id,
        eos_token_id=tok.eos_token_id,
    )
    prompt_len = batch["input_ids"].shape[1]
    return [tok.decode(seq[prompt_len:], skip_special_tokens=True).strip() for seq in out]


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_prediction(text: str) -> str:
    text = str(text or "").strip()
    for marker in ["\nHuman:", "Human:", "\nUser:", "User:", "\nQuestion:", "\nExternal evidence:"]:
        pos = text.find(marker)
        if pos > 0:
            text = text[:pos]
    return text.strip()


def task_gate(question: str) -> str:
    q = squash(question).lower()
    direct_patterns = [
        r"\babbreviation\b",
        r"\bacronym\b",
        r"\bexpanded form\b",
        r"\bstands for\b",
        r"\bstand for\b",
        r"\bnamed entit",
        r"\bner\b",
        r"\bextract\b",
        r"\blist\b.*\bfrom (the )?(discharge summary|case|text)",
        r"\bidentify\b.*\b(discharge summary|case|text)",
        r"\bsimplif(y|ied|ication)\b",
        r"\bparaphrase\b",
    ]
    for pat in direct_patterns:
        if re.search(pat, q):
            return "case_only_direct_extraction"
    return "clinical_rag"


def evidence_text(ev: Dict) -> str:
    title = squash(ev.get("article_title", ""))[:180]
    abstract = squash(ev.get("abstract_text", ""))[:MAX_EVIDENCE_CHARS]
    role = ev.get("relation_v6_role", "")
    label = ev.get("relation_v6_label", ev.get("case_relation_v6", ev.get("comparison_result", "")))
    return squash(f"Role: {role}. Relation: {label}. Title: {title}. Abstract: {abstract}")


def build_prompt(question: str, evidences: List[str], gate: str) -> str:
    q = squash(question)[:MAX_QUERY_CHARS]
    if gate == "case_only_direct_extraction":
        return (
            "You are a clinical information extraction assistant. "
            "Answer using only the patient case text in the Question. "
            "Do not use outside medical knowledge. Do not add explanations unless asked. "
            "Give the shortest complete answer, usually one sentence or a compact list.\n\n"
            f"Question:\n{q}\n\n"
            "Answer:"
        )

    ev = "\n".join(f"[{i + 1}] {e}" for i, e in enumerate(evidences)) or "None."
    return (
        "You are a clinical QA assistant. The patient case is the primary source of truth. "
        "Use external evidence only when it directly helps interpret the case. "
        "Ignore evidence that does not match the patient's PICO. "
        "Answer concisely in 1-3 sentences. Do not restate the whole case.\n\n"
        f"Question:\n{q}\n\n"
        f"External evidence:\n{ev}\n\n"
        "Answer:"
    )


def main():
    tok, llm = load_llm(MODEL_NAME)
    if BACKEND == "vllm":
        from vllm import SamplingParams
        params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=MAX_OUT_TOKENS, seed=42)
    else:
        params = None
    with open(INPUT_PATH, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if MAX_CASES > 0:
        records = records[:MAX_CASES]

    for k in range(1, MAX_EVID + 1):
        prompts, metas = [], []
        for rec in records:
            q = rec.get("question", "").strip()
            if not q:
                continue
            gate = task_gate(q)
            evs = [] if gate == "case_only_direct_extraction" else [
                evidence_text(ev) for ev in rec.get("retrieved_info", [])[:k] if isinstance(ev, dict)
            ]
            prompts.append(build_prompt(q, evs, gate))
            metas.append({
                "question": q,
                "retrieved_evidence_k": k,
                "gate": gate,
                "used_evidences": evs,
                "gold_answer": str(rec.get("answer", "")).strip(),
            })

        results = []
        for start in tqdm(range(0, len(prompts), BATCH_SIZE), desc=f"v7 gated k={k}"):
            batch_prompts = prompts[start:start + BATCH_SIZE]
            if BACKEND == "vllm":
                predictions = [out.outputs[0].text.strip() for out in llm.generate(batch_prompts, params)]
            else:
                predictions = generate_transformers(tok, llm, batch_prompts, 0.0, 1.0, MAX_OUT_TOKENS)
            for meta, pred in zip(metas[start:start + BATCH_SIZE], predictions):
                row = dict(meta)
                row["backend"] = BACKEND
                row["prediction"] = clean_prediction(pred)
                results.append(row)

        out_path = OUT_TMP.format(k)
        with open(out_path, "w", encoding="utf-8") as f:
            for row in results:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[Done] k={k} {len(results)} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
