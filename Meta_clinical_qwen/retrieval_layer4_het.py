import json
import re
import os
import sys
import importlib
from typing import List, Any

"""
Heterogeneity evidence‑claim alignment (v2.5)
• 修复 `build_prompt` 字符串未闭合与重复代码导致的 SyntaxError。
• `build_prompt` 现在接受 tokenizer，并在主流程中传入。
"""

###############################################################################
# Utility functions                                                           #
###############################################################################

def _ensure_numpy_compat():
    numpy_spec = importlib.util.find_spec("numpy")
    if numpy_spec is not None:
        import numpy as _np
        major, minor = map(int, _np.__version__.split(".")[:2])
        if (major, minor) >= (2, 2):
            sys.stderr.write(
                "[ERROR] Detected NumPy >=2.2; vLLM & numba require <=2.1. "
                "Please downgrade via: pip install 'numpy<=2.1.0'\n"
            )
            sys.exit(1)


def load_tokenizer_and_llm(model_name: str):
    """Lazily import transformers & vllm after setting env vars."""
    _ensure_numpy_compat()
    os.environ.setdefault("TRANSFORMERS_NO_ADDITIONAL_CANDIDATE_GENERATOR", "1")
    os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
    os.environ.setdefault("TRANSFORMERS_NO_FLAX", "1")
    os.environ.setdefault("NUMBA_DISABLE_JIT", "1")

    from transformers import AutoTokenizer  # local import
    from vllm import LLM  # local import

    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    tokenizer.model_max_length = 4096
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})
    llm = LLM(model=model_name, max_model_len=tokenizer.model_max_length)
    return tokenizer, llm


def generate_claims(question: str, options: List[str]) -> List[str]:
    q = question.strip().replace("\n", " ")
    return [f"{q} {opt}".strip() for opt in options]

###############################################################################
# LLM inference                                                               #
###############################################################################

LABEL_CHARS = "SOI"
LABEL_MAP = {"S": "Support", "O": "Oppose", "I": "Irrelevant"}


def batch_check_evidence(prompts: List[str], llm: Any) -> List[str]:
    from vllm import SamplingParams  # local import after env vars

    params = SamplingParams(temperature=0.7, top_p=0.9, top_k=50, max_tokens=20)
    outputs = llm.generate(prompts, params)
    results = []
    for out in outputs:
        text = out.outputs[0].text
        answer = text.split("Answer:")[-1].upper()
        labels = re.sub(rf"[^{LABEL_CHARS}]", "", answer)[:5]
        results.append(labels if len(labels) == 5 else "IIIII")
    return results


def build_prompt(evidence: str, claims: List[str], tokenizer, max_len: int = 4096) -> str:
    """Construct prompt; truncate evidence so total tokens < max_len."""
    claim_lines = "\n".join([f"Claim {chr(65+i)}: {c}" for i, c in enumerate(claims)])
    instr = (
        "You are a professional medical expert. "
        "Given ONE piece of evidence and FIVE medical claims, respond after 'Answer:' with a 5-character string. "
        "Each character must be 'S' (Support), 'O' (Oppose), or 'I' (Irrelevant). "
        "Use the order Claim A → Claim E. Do NOT output anything else."
    )
    base_prompt = f"{instr}\nEvidence:\n"
    tail = f"\n{claim_lines}\nAnswer:"

    tail_tokens = len(tokenizer.encode(tail)) + 10  # reserve extra
    avail = max_len - len(tokenizer.encode(base_prompt)) - tail_tokens
    if avail <= 0:
        raise ValueError("Claims section too long for the model context.")

    evidence_str = str(evidence)
    evidence_tokens = tokenizer.encode(evidence_str)[:avail]
    evidence_trunc = tokenizer.decode(evidence_tokens, skip_special_tokens=True)
    return f"{base_prompt}{evidence_trunc}{tail}"

###############################################################################
# Main pipeline                                                               #
###############################################################################

if __name__ == "__main__":
    model_name = "/home/mzsun/pico/qwen7"
    tokenizer, llm = load_tokenizer_and_llm(model_name)

    input_file = "llama_evidence_level_reliability_mmlu2.jsonl"
    output_file = "llama_evidence_claim_alignment_mmlu2.jsonl"

    with open(input_file, "r", encoding="utf-8") as f:
        data_list = [json.loads(line) for line in f]

    for data in data_list:
        infos = data.get("retrieved_info", [])
        data["retrieved_info"] = sorted(infos, key=lambda x: x.get("reliability_score", 0), reverse=True)

    with open(output_file, "w", encoding="utf-8") as f_out:
        for data in data_list:
            options = data.get("options", [])
            if len(options) != 5:
                continue
            claims = generate_claims(data.get("question", ""), options)
            infos = data.get("retrieved_info", [])
            if not infos:
                continue
            prompts = [build_prompt(info.get("abstract_text", ""), claims, tokenizer) for info in infos]
            labels_batch = batch_check_evidence(prompts, llm)

            for info, label_str in zip(infos, labels_batch):
                info["claim_results"] = {
                    f"claim_{chr(65+i)}": LABEL_MAP[label_str[i]] for i in range(5)
                }

            output_data = {
                "question": data.get("question"),
                "options": options,
                "answer": data.get("answer"),
                "retrieved_info": infos,
            }
            f_out.write(json.dumps(output_data, ensure_ascii=False) + "\n")
            f_out.flush()
