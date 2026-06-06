# -*- coding: utf-8 -*-
"""
Llama-3 RAG generation for open-domain QA (long-form answer)
-----------------------------------------------------------
从原来的 MCQ + self-consistency 版本改成：
1. 不再使用选项/字母预测，只做自由生成的长答案。
2. 仍然按 evidence top-k (1..MAX_EVID) 循环，方便看不同证据数量下的输出情况。
3. 强约束 prompt：要求模型严格基于给定证据作答，不编造；如果信息不足要说明。
4. 只做“推理/生成”，不计算任何准确率/F1/EM 等指标（评估部分后面再单独写）。
"""

from __future__ import annotations
import json
import re
from typing import List, Dict, Tuple, Optional
import os
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from tqdm import tqdm

# ------------------------------
# 配置
# ------------------------------
MODEL_NAME = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")
MAX_EVID   = 5
INPUT_PATH = "llama_evidence_E_processed_mmlu2.jsonl"   # 你原来的输入
OUT_TMP    = "llama_rag_generation_evidence_{}.jsonl"   # 每个 evidence_k 一份输出
MAX_OUT_TOKENS = 2560                                    # 每个答案的最大生成长度

# ------------------------------
# 基础函数
# ------------------------------

def load_llm(name: str, default_len: int = 4096):
    """Load tokenizer & vLLM; clamp max_model_len to a safe value (≤ default_len*2)."""
    tok = AutoTokenizer.from_pretrained(name, trust_remote_code=True, use_fast=False)
    max_len = getattr(tok, "model_max_length", None)
    if max_len is None or (isinstance(max_len, int) and max_len > default_len * 2):
        max_len = default_len
    tok.model_max_length = max_len
    if tok.pad_token is None:
        tok.add_special_tokens({"pad_token": tok.eos_token})
    llm = LLM(model=name, max_model_len=max_len, dtype="bfloat16")
    return tok, llm


def extract_abstract(meta: Dict | None) -> str:
    """从 retrieved_info 中取出 abstract_text。"""
    return (meta or {}).get("abstract_text", "").strip()


def squash_whitespace(text: str) -> str:
    """
    只做“无损压缩”：合并多余的空格/换行，不做截断和语义压缩。
    这样可以在不丢信息的前提下，稍微减少 token 数。
    """
    # 把各种空白统一成单个空格
    text = re.sub(r"\s+", " ", text)
    return text.strip()


# ------------------------------
# Prompt 生成（开放式回答版本）
# ------------------------------

def build_prompt_openqa(query: str, evid: List[str]) -> str:
    """
    强约束 prompt，用于长答案开放域问答。
    这里假设 query 里已经包含了临床摘要/病历 + 问题描述（就像你给的例子那样）。
    evid 是 RAG 检索到的外部文献摘要（可以帮助，但不能覆盖/改变病历事实）。
    """
    # 对长文本做一下空白压缩，避免 token 浪费，但不删除任何内容
    query_compact = squash_whitespace(query)
    evid_compact  = [squash_whitespace(e) for e in evid if e.strip()]

    evid_formatted = "\n\n".join(
        [f"External evidence {i+1}:\n{e}" for i, e in enumerate(evid_compact)]
    ) or "None."

    system_instructions = (
        "You are a careful and precise medical reasoning assistant.\n"
        "You will be given a detailed patient case description (inside the Question field) "
        "and optionally some external literature abstracts (External evidence).\n"
        "Your task is to answer the question strictly based on the information given. "
        "DO NOT invent or assume facts that are not stated in the question or external evidence.\n"
        "If the provided information is insufficient to answer the question, say "
        "\"Insufficient information to answer.\" and briefly explain what is missing.\n"
        "Your answer should be concise but complete, focusing on the clinical reasoning relevant "
        "to the question, and written in clear, professional language.\n"
    )

    prompt = (
        f"{system_instructions}\n"
        "--------------------\n"
        f"Question (includes patient case and the exact query):\n{query_compact}\n\n"
        f"External evidence:\n{evid_formatted}\n\n"
        "Now provide the best possible answer to the question, in one coherent paragraph or a few short paragraphs.\n\n"
        "Answer:"
    )
    return prompt


# ------------------------------
# 主流程：只做推理/生成，不做评估
# ------------------------------

def main():
    tokenizer, llm = load_llm(MODEL_NAME)
    records = [json.loads(l) for l in open(INPUT_PATH, encoding="utf-8")]

    # 按 evidence_k 循环，保持你原来的结构
    for evid_k in range(1, MAX_EVID + 1):
        print(f"\n=== Generating answers with top-{evid_k} retrieved evidences ===")
        results = []

        # 如果你想限制条数（比如调试），可以改这里的切片
        for rec in tqdm(records):
            # question 里已经含有长的 discharge summary + question
            q = rec.get("question", "").strip()
            gold_answer = rec.get("answer", "").strip()  # 现在 gold 在 answer 字段里

            # 取前 evid_k 条检索证据
            retrieved = rec.get("retrieved_info", [])[:evid_k]
            evidences = [extract_abstract(x) for x in retrieved if extract_abstract(x)]

            # 如果没有 question 或没有任何 evidence，也还是可以只用 question 来答
            # 这里的策略是：必须有 question；evidence 可选
            if not q:
                continue

            prompt = build_prompt_openqa(q, evidences)

            # 推理 / 生成一个答案（温度为 0，保证稳定性；后面如果你想做 self-consistency，再扩展）
            params = SamplingParams(
                temperature=0.0,
                top_p=1.0,
                max_tokens=MAX_OUT_TOKENS,
            )
            out = llm.generate([prompt], params)[0]
            pred_text = out.outputs[0].text.strip()

            results.append({
                "question": q,
                "retrieved_evidence_k": evid_k,
                "used_evidences": evidences,  # 方便之后调试和 error analysis
                "prediction": pred_text,
                "gold_answer": gold_answer,   # 只存起来，后面评估用
            })

        # 写文件（每个 evid_k 一个 jsonl）
        out_path = OUT_TMP.format(evid_k)
        with open(out_path, "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

        print(f"Evidence {evid_k}: generated {len(results)} answers → {out_path}")

    # 这里先不画图，因为目前还没有任何数值指标（accuracy/F1 等），只做生成
    print("All generations finished. Evaluation will be done in a separate script.")


if __name__ == "__main__":
    main()
