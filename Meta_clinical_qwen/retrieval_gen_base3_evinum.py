# -*- coding: utf-8 -*-
"""
True baseline3 design (LLM rerank -> generate with top-1/2/3 evidences)

核心流程：
1) 对每个样本：从 retrieved_info 里取前 RERANK_CAND_K 条作为候选
2) 让 LLM 输出“最有价值的3条证据的有序索引”（重要性从高到低）
3) 生成阶段分别用 rerank 后证据的前 1/2/3 条生成答案
4) 输出 3 个文件：OUT_TEMPLATE.format(1/2/3)，与原 base3 一致

输出格式保持原 base3（不新增字段）：
  question / answer / goldoption / first_option / correct / retrieved_info /
  retrieved_evidence_k / temperature / (options 可选) / task
"""

import os
import re
import json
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

# 仍然输出三个文件：..._1.jsonl ..._2.jsonl ..._3.jsonl（和原 base3 一样）
OUT_TEMPLATE = os.environ.get("OUT_TEMPLATE", "llama_generation_evidence_base3_mmlu_{}.jsonl")
OUT_PNG = os.environ.get("OUT_PNG", "openqa_length_vs_evidence_num_base3.png")

MAX_QUERIES = int(os.environ.get("MAX_QUERIES", "2000"))

# 生成阶段的证据数 sweep（必须是 1,2,3 才符合你说的 “三个文件”）
EVIDENCE_NUMS_ENV = os.environ.get("EVIDENCE_NUMS", "1,2,3")
EVIDENCE_NUMS = [int(x.strip()) for x in EVIDENCE_NUMS_ENV.split(",") if x.strip()]
EVIDENCE_NUMS = [k for k in EVIDENCE_NUMS if k in (1, 2, 3)] or [1, 2, 3]

# rerank 候选池大小：从 retrieved_info 前多少条里挑（你可以设 10 或 20 等）
RERANK_CAND_K = int(os.environ.get("RERANK_CAND_K", "10"))

# rerank 最多选出 3 条（排序结果）
TOP_M = 3

# rerank 设成稳定
RERANK_TEMPERATURE = float(os.environ.get("RERANK_TEMPERATURE", "0"))
RERANK_MAX_TOKENS = int(os.environ.get("RERANK_MAX_TOKENS", "96"))

# 生成阶段温度（沿用原 base3）
TEMPERATURE = float(os.environ.get("TEMPERATURE", "1.0"))

BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "64"))
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))
MAX_NEW_TOKENS = int(os.environ.get("MAX_NEW_TOKENS", "256"))

# 生成阶段 reserved
RESERVED_TOKENS = int(os.environ.get("RESERVED_TOKENS", str(MAX_NEW_TOKENS + 64)))
# rerank prompt 更长，单独留
RESERVED_TOKENS_RERANK = int(os.environ.get("RESERVED_TOKENS_RERANK", "256"))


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
    print(f"Loaded. MAX_MODEL_LEN={MAX_MODEL_LEN}, BATCH_SIZE={BATCH_SIZE}, MAX_NEW_TOKENS={MAX_NEW_TOKENS}")
    return hf_tok, llm, vtok


def truncate_prompt_vtok(text: str, vtok, max_model_len: int, reserved: int) -> str:
    ids = vtok.encode(text)
    limit = max(1, max_model_len - reserved)
    if len(ids) <= limit:
        return text
    return vtok.decode(ids[:limit])


# ==============================
# Prompts
# ==============================
def build_prompt_rerank(query: str, evidences: List[str]) -> str:
    """
    输出一个“有序”的 JSON 数组（重要性从高到低），长度<=3，1-based。
    例：[3,1,7]
    """
    system = (
        "You are an expert medical evidence ranker. "
        "Given a clinical question and multiple evidence snippets, "
        "select the THREE most valuable snippets and order them from most to least useful."
    )
    context = "\n\n".join([f"Evidence {i+1}:\n{e}" for i, e in enumerate(evidences)]) or "None."
    instruction = (
        "Return ONLY a JSON array of 1-based indices, ordered from most useful to least useful. "
        "The array length must be 3 if possible (or fewer if there are fewer candidates). "
        "No explanations, no extra text, no markdown."
    )
    return (
        f"{system}\n\n"
        f"Question:\n{query}\n\n"
        f"Candidates:\n{context}\n\n"
        f"{instruction}\n"
        f"Answer:"
    )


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


# ==============================
# Parsing
# ==============================
def parse_answer_text(text: str) -> str:
    if not text:
        return ""
    t = text.strip()
    t = re.sub(r"^\s*(final answer:)\s*", "", t, flags=re.IGNORECASE)
    t = re.sub(r"^\s*(answer:)\s*", "", t, flags=re.IGNORECASE)
    return t.strip()


def parse_rerank_indices(raw: str, n_candidates: int) -> List[int]:
    """
    解析 rerank 输出的 JSON array（1-based），返回 0-based，有序去重，最多3个。
    """
    if n_candidates <= 0:
        return []

    s = (raw or "").strip()
    nums: List[int] = []

    # JSON 优先
    try:
        obj = json.loads(s)
        if isinstance(obj, list):
            for x in obj:
                if isinstance(x, int):
                    nums.append(x)
                elif isinstance(x, str) and re.fullmatch(r"\d+", x.strip()):
                    nums.append(int(x.strip()))
    except Exception:
        pass

    if not nums:
        nums = [int(x) for x in re.findall(r"\d+", s)]

    picked: List[int] = []
    seen = set()
    for x in nums:
        idx = x - 1
        if 0 <= idx < n_candidates and idx not in seen:
            picked.append(idx)
            seen.add(idx)
        if len(picked) >= TOP_M:
            break

    # 解析失败就退化为顺序前3
    if not picked:
        picked = list(range(min(TOP_M, n_candidates)))

    # 不足3则补齐（保持“有序列表”概念）
    if len(picked) < min(TOP_M, n_candidates):
        for j in range(n_candidates):
            if j not in seen:
                picked.append(j)
                seen.add(j)
            if len(picked) >= min(TOP_M, n_candidates):
                break

    return picked[: min(TOP_M, n_candidates)]


# ==============================
# vLLM generation helpers
# ==============================
def batch_generate(
    prompts: List[str],
    llm,
    *,
    temperature: float,
    max_tokens: int,
    top_p: float = 0.95,
    top_k: int = 50,
) -> List[str]:
    params = SamplingParams(
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        max_tokens=max_tokens,
    )
    outs = llm.generate(prompts, params)
    return [o.outputs[0].text for o in outs]


# ==============================
# Main
# ==============================
def main():
    _, llm, vtok = load_vllm(MODEL_NAME)
    data_all = read_jsonl(INPUT_FILE)

    # 取 MAX_QUERIES
    data: List[Dict[str, Any]] = []
    for ev in data_all:
        if len(data) >= MAX_QUERIES:
            break
        infos = ev.get("retrieved_info", []) or []
        if len(infos) >= 1:
            data.append(ev)

    print(f"Using {len(data)} samples (<=MAX_QUERIES={MAX_QUERIES})")

    # ------------------------------
    # Pass A: rerank ONCE per sample
    # ------------------------------
    rerank_prompts: List[str] = []
    cand_infos_list: List[List[Dict[str, Any]]] = []

    for ev in data:
        q = (ev.get("question") or "").strip()
        infos = ev.get("retrieved_info", []) or []
        cand_infos = infos[:RERANK_CAND_K] if RERANK_CAND_K > 0 else infos
        cand_texts = [extract_abstract(x) for x in cand_infos]

        p = build_prompt_rerank(q, cand_texts)
        p = truncate_prompt_vtok(p, vtok, MAX_MODEL_LEN, RESERVED_TOKENS_RERANK)

        rerank_prompts.append(p)
        cand_infos_list.append(cand_infos)

    rerank_raw: List[str] = []
    for i in range(0, len(rerank_prompts), BATCH_SIZE):
        rerank_raw.extend(
            batch_generate(
                rerank_prompts[i : i + BATCH_SIZE],
                llm,
                temperature=RERANK_TEMPERATURE,
                max_tokens=RERANK_MAX_TOKENS,
                top_p=1.0,
                top_k=1,
            )
        )

    # 得到每个样本的“排序后三条证据”
    reranked_top3_infos: List[List[Dict[str, Any]]] = []
    for cand_infos, raw in zip(cand_infos_list, rerank_raw):
        if not cand_infos:
            reranked_top3_infos.append([])
            continue
        picked0 = parse_rerank_indices(raw, n_candidates=len(cand_infos))
        selected = [cand_infos[j] for j in picked0]  # 有序
        reranked_top3_infos.append(selected)

    # ------------------------------
    # Pass B: generate for k=1/2/3 (输出三个文件)
    # ------------------------------
    avg_lengths: List[float] = []
    ks_sorted = sorted(EVIDENCE_NUMS)

    for k in ks_sorted:
        print(f"\n=== generate with top-{k} reranked evidences (from top-3) | temp={TEMPERATURE} ===")

        prompts: List[str] = []
        metas: List[Tuple[str, str, List[Dict[str, Any]], Any]] = []

        for ev, top3 in zip(data, reranked_top3_infos):
            q = (ev.get("question") or "").strip()
            gold = ev.get("answer", "")
            options = ev.get("options", None)

            use_infos = top3[:k]  # 关键：排序后取前k（k=1,2,3）
            evid_texts = [extract_abstract(x) for x in use_infos]

            p = build_prompt_openqa(q, evid_texts)
            p = truncate_prompt_vtok(p, vtok, MAX_MODEL_LEN, RESERVED_TOKENS)

            prompts.append(p)
            metas.append((q, gold, use_infos, options))

        raw: List[str] = []
        for i in range(0, len(prompts), BATCH_SIZE):
            raw.extend(
                batch_generate(
                    prompts[i : i + BATCH_SIZE],
                    llm,
                    temperature=TEMPERATURE,
                    max_tokens=MAX_NEW_TOKENS,
                )
            )

        out_path = OUT_TEMPLATE.format(k)
        lengths: List[int] = []

        with open(out_path, "w", encoding="utf-8") as f:
            for (q, gold, use_infos, options), out_text in zip(metas, raw):
                pred_text = parse_answer_text(out_text)
                lengths.append(len(pred_text.split()))

                # 保持原 base3 输出字段（不新增）
                rec = {
                    "question": q,
                    "answer": pred_text,
                    "goldoption": gold,
                    "first_option": "N/A",
                    "correct": 0,
                    "retrieved_info": use_infos,
                    "retrieved_evidence_k": len(use_infos),
                    "temperature": TEMPERATURE,
                    "task": "openqa",
                }
                if options is not None:
                    rec["options"] = options

                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

        avg_len = float(sum(lengths) / max(1, len(lengths)))
        avg_lengths.append(avg_len)
        print(f"Saved: {out_path} | avg_word_len={avg_len:.1f} | samples={len(lengths)}")

    # ------------------------------
    # Plot（x=1/2/3）
    # ------------------------------
    try:
        plt.figure(figsize=(8, 6))
        plt.plot(ks_sorted, avg_lengths, marker="o")
        plt.title("Avg Answer Length vs Evidence Num (base3: LLM rerank then generate)")
        plt.xlabel("Evidence num used for generation (1/2/3)")
        plt.ylabel("Avg word count")
        plt.xticks(ks_sorted)
        plt.grid(True)
        plt.savefig(OUT_PNG)
        print(f"Plot saved: {OUT_PNG}")
    except Exception as e:
        print(f"[WARN] plot failed: {e}")


if __name__ == "__main__":
    main()
