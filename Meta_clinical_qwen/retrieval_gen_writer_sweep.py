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
VARIANT = os.environ.get("VARIANT", "case_first")
EVID_K = int(os.environ.get("EVID_K", "2"))
TEMPERATURE = float(os.environ.get("TEMPERATURE", "0.0"))
TOP_P = float(os.environ.get("TOP_P", "1.0"))
OUT_PATH = os.environ.get("OUT_PATH", f"llama_rag_generation_writer_{VARIANT}_k{EVID_K}_t{TEMPERATURE}.jsonl")
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "24"))
MAX_OUT_TOKENS = int(os.environ.get("MAX_OUT_TOKENS", "160"))
MAX_CASES = int(os.environ.get("MAX_CASES", "0"))
MAX_QUERY_CHARS = int(os.environ.get("MAX_QUERY_CHARS", "5600"))
MAX_EVIDENCE_CHARS = int(os.environ.get("MAX_EVIDENCE_CHARS", "550"))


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
    texts = []
    for seq in out:
        texts.append(tok.decode(seq[prompt_len:], skip_special_tokens=True).strip())
    return texts


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def clean_prediction(text: str) -> str:
    text = str(text or "").strip()
    for marker in ["\nHuman:", "Human:", "\nUser:", "User:", "\nQuestion:", "\nPatient case and question:"]:
        pos = text.find(marker)
        if pos > 0:
            text = text[:pos]
    return text.strip()


def task_gate(question: str) -> str:
    q = squash(question).lower()
    pats = [
        "abbreviation", "acronym", "expanded form", "stands for", "stand for",
        "named entit", "ner", "simplify", "paraphrase", "extract"
    ]
    return "direct_extraction" if any(p in q for p in pats) else "clinical_rag"


def ev_text(ev: Dict) -> str:
    title = squash(ev.get("article_title", ""))[:160]
    abstract = squash(ev.get("abstract_text", ""))[:MAX_EVIDENCE_CHARS]
    rel = ev.get("relation_v6_label") or ev.get("case_relation_v6") or ev.get("comparison_result", "")
    role = ev.get("relation_v6_role", "")
    return squash(f"Role={role}; Relation={rel}; Title={title}; Abstract={abstract}")


def pick_evidence(row: Dict, k: int) -> List[str]:
    evs = [ev for ev in row.get("retrieved_info", []) if isinstance(ev, dict)]
    # Prefer non-irrelevant evidence, but keep fallback to original ranking.
    useful = [
        ev for ev in evs
        if str(ev.get("relation_v6_label") or ev.get("case_relation_v6") or ev.get("comparison_result", "")).lower()
        in {"supports", "background", "contradicts"}
    ]
    chosen = useful[:k] if len(useful) >= k else (useful + [ev for ev in evs if ev not in useful])[:k]
    return [ev_text(ev) for ev in chosen]


def build_prompt(question: str, evidences: List[str], gate: str) -> str:
    q = squash(question)[:MAX_QUERY_CHARS]
    ev = "\n".join(f"[{i + 1}] {e}" for i, e in enumerate(evidences)) or "None."

    if gate == "direct_extraction":
        return (
            "You are a clinical information extraction assistant.\n"
            "Use only the patient case text. Ignore external medical knowledge.\n"
            "Return the exact requested phrase, abbreviation expansion, entity list, or paraphrase.\n"
            "Be brief. Do not explain.\n\n"
            f"Question:\n{q}\n\n"
            "Answer:"
        )

    if VARIANT == "verify":
        return (
            "You are a careful clinical QA assistant.\n"
            "Step 1: infer the answer from the patient case.\n"
            "Step 2: use the external evidence only as a safety check.\n"
            "If evidence conflicts with the patient case, trust the patient case.\n"
            "Output only the final answer in 1-2 concise clinical sentences. Do not mention steps or evidence.\n\n"
            f"Patient case and question:\n{q}\n\n"
            f"External evidence for safety check:\n{ev}\n\n"
            "Final answer:"
        )

    if VARIANT == "evidence_last":
        return (
            "Answer the clinical question primarily from the patient case. "
            "After forming the answer, consider whether the external evidence changes it. "
            "Usually it should not override the patient case. "
            "Give a concise final answer without citing evidence.\n\n"
            f"Patient case and question:\n{q}\n\n"
            f"External evidence:\n{ev}\n\n"
            "Answer:"
        )

    # case_first default
    return (
        "You are a rigorous clinical reasoning assistant. The patient case is the source of truth.\n"
        "Use external evidence only if it directly matches the patient's PICO and helps avoid overclaiming.\n"
        "Ignore irrelevant evidence. Answer in 1-2 concise sentences, matching the requested output style.\n"
        "Do not cite evidence or add background explanations.\n\n"
        f"Patient case and question:\n{q}\n\n"
        f"Optional external evidence:\n{ev}\n\n"
        "Answer:"
    )


def main():
    tok, llm = load_llm(MODEL_NAME)
    if BACKEND == "vllm":
        from vllm import SamplingParams
        params = SamplingParams(temperature=TEMPERATURE, top_p=TOP_P, max_tokens=MAX_OUT_TOKENS, seed=42)
    else:
        params = None
    with open(INPUT_PATH, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    if MAX_CASES > 0:
        records = records[:MAX_CASES]

    prompts, metas = [], []
    for rec in records:
        q = rec.get("question", "").strip()
        if not q:
            continue
        gate = task_gate(q)
        evidences = [] if gate == "direct_extraction" else pick_evidence(rec, EVID_K)
        prompts.append(build_prompt(q, evidences, gate))
        metas.append({
            "question": q,
            "writer_variant": VARIANT,
            "temperature": TEMPERATURE,
            "evidence_k": EVID_K,
            "gate": gate,
            "used_evidences": evidences,
            "gold_answer": str(rec.get("answer", "")).strip(),
        })

    results = []
    for start in tqdm(range(0, len(prompts), BATCH_SIZE), desc=f"{VARIANT} k={EVID_K} t={TEMPERATURE}"):
        batch_prompts = prompts[start:start + BATCH_SIZE]
        if BACKEND == "vllm":
            predictions = [out.outputs[0].text.strip() for out in llm.generate(batch_prompts, params)]
        else:
            predictions = generate_transformers(tok, llm, batch_prompts, TEMPERATURE, TOP_P, MAX_OUT_TOKENS)
        for meta, pred in zip(metas[start:start + BATCH_SIZE], predictions):
            row = dict(meta)
            row["backend"] = BACKEND
            row["prediction"] = clean_prediction(pred)
            results.append(row)

    with open(OUT_PATH, "w", encoding="utf-8") as f:
        for row in results:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"[Done] {len(results)} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
