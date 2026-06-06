# -*- coding: utf-8 -*-
"""
eval_selected_outputs.py
--------------------------------------------------
只评估你“写死”的输出文件（baseline1/2/3 + main），缺文件自动跳过，
并输出一个总表 CSV（默认: selected_runs_summary.csv）。

兼容两类 JSONL schema：
1) main (retrieval_gen.py 输出)
   {
     "question": "...",
     "prediction": "...",
     "gold_answer": "...",
     "used_evidences": [...]
   }

2) baseline (base1/2/3 输出，兼容你旧/新版本)
   {
     "question": "...",
     "answer": "...",          # 模型生成文本（openQA）
     "goldoption": "...",      # gold（文本或字母都可）
     "retrieved_info": [...]
   }
   也可能包含 options/first_option/correct 等（会被忽略或用于MC统计）

输出 CSV 列包含：
group, setting, file, n, evidence_k, temperature,
soft_precision, soft_recall, soft_f1, semantic_similarity,
judge_correct_pct, judge_partial_pct, judge_incorrect_pct,
strict_acc, lenient_acc, mc_coverage, mc_acc

使用：
  python eval_selected_outputs.py
  python eval_selected_outputs.py --out_csv my.csv --no_judge
  python eval_selected_outputs.py --max_samples 200

可选环境变量（vLLM Judge）：
  JUDGE_MODEL_PATH=/home/mzsun/META/llama3
  MAX_MODEL_LEN=4096
  JUDGE_BATCH=64
  JUDGE_MAX_NEW_TOKENS=16
"""

import os
import re
import json
import csv
import argparse
from collections import Counter
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from sentence_transformers import SentenceTransformer, util

# vLLM judge（可关闭）
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams


# ============================================================
# 写死的 runs 列表（按你刚确认的文件名）
# ============================================================
def build_runs() -> List[Dict[str, str]]:
    runs: List[Dict[str, str]] = []

    # baseline1: 只用 temp=0.5
    runs.append({
        "group": "baseline1",
        "setting": "temp=0.5",
        "path": "llama_generation_base1_final3_temp0.5.jsonl",
        "evidence_k": "",
        "temperature": "0.5",
    })

    # baseline2: evidence_k = 1..5
    for k in [1, 2, 3]:
        runs.append({
            "group": "baseline2",
            "setting": f"evidence_k={k}",
            "path": f"llama_generation_evidence_base2_mmlu_{k}.jsonl",
            "evidence_k": str(k),
            "temperature": "",
        })

    # baseline3: evidence_k = 2,4
    for k in [1,2,3]:
        runs.append({
            "group": "baseline3",
            "setting": f"evidence_k={k}",
            "path": f"llama_generation_evidence_base3_mmlu_{k}.jsonl",
            "evidence_k": str(k),
            "temperature": "",
        })

    # main: evidence_k = 1..5
    for k in [1, 2, 3, 4, 5]:
        runs.append({
            "group": "main",
            "setting": f"evidence_k={k}",
            "path": f"llama_rag_generation_evidence_{k}.jsonl",
            "evidence_k": str(k),
            "temperature": "0.0",
        })

    return runs


# ============================================================
# SBERT + Judge 配置
# ============================================================
SBERT_PATH = os.environ.get("SBERT_PATH", "/home/mzsun/pico/scibert_stsb")

JUDGE_MODEL_PATH = os.environ.get("JUDGE_MODEL_PATH", "/home/mzsun/META/llama3")
MAX_MODEL_LEN = int(os.environ.get("MAX_MODEL_LEN", "4096"))
JUDGE_MAX_NEW_TOKENS = int(os.environ.get("JUDGE_MAX_NEW_TOKENS", "16"))
JUDGE_BATCH = int(os.environ.get("JUDGE_BATCH", "64"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

VALID_LETTERS = {"A", "B", "C", "D", "E"}
LETTER_TO_INDEX = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}

JUDGE_PROMPT = """
You are a clinical QA evaluator.

Decide whether the model answer is acceptable given the ground truth.

Guidelines (LENIENT):
- Accept paraphrases and different wording.
- Accept different formatting.
- Minor missing or additional details are acceptable.
- Mark INCORRECT only if the answer contradicts the text or misses most key facts.

Return ONLY one word:
correct / partial / incorrect
""".strip()


# ============================================================
# CLI
# ============================================================
def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_csv", default="selected_runs_summary_llama.csv", help="输出 CSV 文件名")
    ap.add_argument("--max_samples", type=int, default=0, help=">0 则每个文件只评估前 N 条")
    ap.add_argument("--no_judge", action="store_true", help="关闭 LLM judge（更快）")
    ap.add_argument("--no_sbert", action="store_true", help="关闭 SBERT（只算 MC 指标；最快）")
    return ap.parse_args()


# ============================================================
# JSONL 读取
# ============================================================
def read_jsonl(path: str, max_samples: int = 0) -> List[Dict[str, Any]]:
    data: List[Dict[str, Any]] = []
    with open(path, "r", encoding="utf-8") as f:
        for ln, line in enumerate(f, 1):
            if max_samples > 0 and len(data) >= max_samples:
                break
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSONL 解析错误] {path} line {ln}: {e} | {line[:120]}")
    return data


# ============================================================
# 统一样本 schema
# 返回: question, pred_text, gold_text, extra
# extra: mc_pair_valid / pred_letter / gold_letter
# ============================================================
def normalize_sample(x: Dict[str, Any]) -> Tuple[str, str, str, Dict[str, Any]]:
    q = (x.get("question") or "").strip()

    # prediction / answer
    pred = x.get("prediction", None)
    if pred is None:
        pred = x.get("answer", "")
    pred = (pred or "").strip()

    # gold_answer / goldoption / answer（注意 baseline 的 answer 是 prediction，不是 gold）
    gold = x.get("gold_answer", None)
    if gold is None:
        gold = x.get("goldoption", None)
    if gold is None:
        # 有些主数据可能写成 gold
        gold = x.get("gold", "")
    gold = (gold or "").strip()

    # MC 评估（可选）：如果 pred/gold 都是字母 A-E
    pred_letter = None
    gold_letter = None

    # pred 字母：优先用 first_option，否则从 pred/answer 文本提取
    fo = x.get("first_option", None)
    if isinstance(fo, str) and fo.strip().upper() in VALID_LETTERS:
        pred_letter = fo.strip().upper()
    else:
        m = re.search(r"\b([A-E])\b", pred.strip(), re.IGNORECASE)
        if m:
            pred_letter = m.group(1).upper()

    # gold 字母：goldoption 可能是 A-E
    if gold.strip().upper() in VALID_LETTERS:
        gold_letter = gold.strip().upper()
    else:
        # 有些数据 gold 是长文本，不处理为 MC
        gold_letter = None

    extra = {
        "mc_pair_valid": (pred_letter in VALID_LETTERS and gold_letter in VALID_LETTERS),
        "pred_letter": pred_letter,
        "gold_letter": gold_letter,
    }
    return q, pred, gold, extra


# ============================================================
# SBERT metrics
# ============================================================
def sent_split(text: str) -> List[str]:
    if not text:
        return []
    text = text.strip()
    return [s.strip() for s in re.split(r"[.!?]\s+", text) if s.strip()]


def soft_f1_sbert(pred: str, gold: str, sbert: SentenceTransformer) -> Dict[str, float]:
    pred_sents = sent_split(pred)
    gold_sents = sent_split(gold)
    if not pred_sents or not gold_sents:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}

    emb_pred = sbert.encode(pred_sents, convert_to_tensor=True)
    emb_gold = sbert.encode(gold_sents, convert_to_tensor=True)
    sim = util.cos_sim(emb_gold, emb_pred)

    recall = sim.max(dim=1).values.mean().item()
    precision = sim.max(dim=0).values.mean().item()
    f1 = 0.0 if (precision + recall) == 0 else (2 * precision * recall / (precision + recall))

    return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}


def semantic_similarity(pred: str, gold: str, sbert: SentenceTransformer) -> float:
    ep = sbert.encode([pred], convert_to_tensor=True)
    eg = sbert.encode([gold], convert_to_tensor=True)
    return float(util.cos_sim(ep, eg)[0][0].item())


# ============================================================
# vLLM Judge（批量）
# ============================================================
def truncate_to_fit(prompt: str, tokenizer: AutoTokenizer, max_len: int) -> str:
    ids = tokenizer.encode(prompt, add_special_tokens=False)
    if len(ids) <= max_len:
        return prompt
    ids = ids[:max_len]
    return tokenizer.decode(ids, skip_special_tokens=False)


def build_judge_prompt(question: str, gold: str, pred: str,
                       tok: AutoTokenizer, max_model_len: int, max_new_tokens: int) -> str:
    prompt = (
        f"{JUDGE_PROMPT}\n\n"
        f"Question:\n{question}\n\n"
        f"Ground truth:\n{gold}\n\n"
        f"Model answer:\n{pred}\n\n"
        f"Judgment:"
    )
    reserve = max_new_tokens + 32
    max_prompt_tokens = max(256, max_model_len - reserve)
    return truncate_to_fit(prompt, tok, max_prompt_tokens)


def parse_judge_output(text: str) -> str:
    t = (text or "").lower()
    m = re.findall(r"\b(correct|partial|incorrect)\b", t)
    return m[-1] if m else "incorrect"


class VLLMJudge:
    def __init__(self, model_path: str, max_model_len: int, max_new_tokens: int):
        self.tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True, use_fast=False)
        self.tok.model_max_length = max_model_len
        if self.tok.pad_token is None:
            self.tok.add_special_tokens({"pad_token": self.tok.eos_token})

        self.llm = LLM(model=model_path, max_model_len=max_model_len)
        self.params = SamplingParams(temperature=0.0, top_p=1.0, max_tokens=max_new_tokens)
        self.max_model_len = max_model_len
        self.max_new_tokens = max_new_tokens

    def judge_batch(self, triples: List[Tuple[str, str, str]]) -> List[str]:
        prompts = [
            build_judge_prompt(q, g, p, self.tok, self.max_model_len, self.max_new_tokens)
            for (q, g, p) in triples
        ]
        outs = self.llm.generate(prompts, self.params)
        labels: List[str] = []
        for out in outs:
            gen = out.outputs[0].text.strip()
            labels.append(parse_judge_output(gen))
        return labels


# ============================================================
# Evaluate one file
# ============================================================
def evaluate_file(
    path: str,
    max_samples: int,
    sbert: Optional[SentenceTransformer],
    judge: Optional[VLLMJudge],
    do_sbert: bool,
    do_judge: bool,
) -> Dict[str, Any]:
    data = read_jsonl(path, max_samples=max_samples)
    n = len(data)

    if n == 0:
        return {
            "n": 0,
            "soft_precision": np.nan,
            "soft_recall": np.nan,
            "soft_f1": np.nan,
            "similarity": np.nan,
            "judge_correct_pct": np.nan,
            "judge_partial_pct": np.nan,
            "judge_incorrect_pct": np.nan,
            "strict_acc": np.nan,
            "lenient_acc": np.nan,
            "mc_acc": np.nan,
            "mc_coverage": 0.0,
        }

    soft_ps, soft_rs, soft_f1s, sims = [], [], [], []
    judge_labels: List[str] = []
    mc_valid = 0
    mc_correct = 0

    # 先 normalize，方便批量 judge
    norm: List[Tuple[str, str, str, Dict[str, Any]]] = []
    for x in data:
        q, pred, gold, extra = normalize_sample(x)
        norm.append((q, pred, gold, extra))

        # MC 统计
        if extra["mc_pair_valid"]:
            mc_valid += 1
            if extra["pred_letter"] == extra["gold_letter"]:
                mc_correct += 1

        if do_sbert and sbert is not None:
            sf = soft_f1_sbert(pred, gold, sbert)
            sim = semantic_similarity(pred, gold, sbert)
            soft_ps.append(sf["precision"])
            soft_rs.append(sf["recall"])
            soft_f1s.append(sf["f1"])
            sims.append(sim)

    # vLLM judge 批量
    if do_judge and judge is not None:
        triples = [(q, gold, pred) for (q, pred, gold, _) in norm]
        for i in range(0, len(triples), JUDGE_BATCH):
            chunk = triples[i:i + JUDGE_BATCH]
            judge_labels.extend(judge.judge_batch(chunk))

    # aggregate
    out: Dict[str, Any] = {"n": n}

    if do_sbert and sbert is not None:
        out["soft_precision"] = float(np.mean(soft_ps)) if soft_ps else 0.0
        out["soft_recall"] = float(np.mean(soft_rs)) if soft_rs else 0.0
        out["soft_f1"] = float(np.mean(soft_f1s)) if soft_f1s else 0.0
        out["similarity"] = float(np.mean(sims)) if sims else 0.0
    else:
        out["soft_precision"] = np.nan
        out["soft_recall"] = np.nan
        out["soft_f1"] = np.nan
        out["similarity"] = np.nan

    if do_judge and judge is not None:
        jc = Counter(judge_labels)
        out["judge_correct_pct"] = jc.get("correct", 0) / n
        out["judge_partial_pct"] = jc.get("partial", 0) / n
        out["judge_incorrect_pct"] = jc.get("incorrect", 0) / n
        out["strict_acc"] = out["judge_correct_pct"]
        out["lenient_acc"] = out["judge_correct_pct"] + out["judge_partial_pct"]
    else:
        out["judge_correct_pct"] = np.nan
        out["judge_partial_pct"] = np.nan
        out["judge_incorrect_pct"] = np.nan
        out["strict_acc"] = np.nan
        out["lenient_acc"] = np.nan

    out["mc_coverage"] = mc_valid / n
    out["mc_acc"] = (mc_correct / mc_valid) if mc_valid > 0 else np.nan

    return out


# ============================================================
# Main
# ============================================================
def main():
    args = parse_args()
    runs = build_runs()

    do_sbert = (not args.no_sbert)
    do_judge = (not args.no_judge)

    sbert = None
    if do_sbert:
        print("Loading SBERT...")
        sbert = SentenceTransformer(SBERT_PATH)

    judge = None
    if do_judge:
        print("Loading vLLM Judge...")
        judge = VLLMJudge(
            model_path=JUDGE_MODEL_PATH,
            max_model_len=MAX_MODEL_LEN,
            max_new_tokens=JUDGE_MAX_NEW_TOKENS,
        )

    rows: List[Dict[str, Any]] = []

    print("\n========== Evaluating selected runs ==========\n")
    for r in runs:
        path = r["path"]
        if not os.path.exists(path):
            print(f"[SKIP] Missing: {path}")
            continue

        print(f"[RUN] {r['group']} | {r['setting']} | file={path}")
        metrics = evaluate_file(
            path=path,
            max_samples=args.max_samples,
            sbert=sbert,
            judge=judge,
            do_sbert=do_sbert,
            do_judge=do_judge,
        )

        row = {
            "group": r["group"],
            "setting": r["setting"],
            "file": path,
            "n": metrics["n"],
            "evidence_k": r.get("evidence_k", ""),
            "temperature": r.get("temperature", ""),
            "soft_precision": metrics["soft_precision"],
            "soft_recall": metrics["soft_recall"],
            "soft_f1": metrics["soft_f1"],
            "semantic_similarity": metrics["similarity"],
            "judge_correct_pct": metrics["judge_correct_pct"],
            "judge_partial_pct": metrics["judge_partial_pct"],
            "judge_incorrect_pct": metrics["judge_incorrect_pct"],
            "strict_acc": metrics["strict_acc"],
            "lenient_acc": metrics["lenient_acc"],
            "mc_coverage": metrics["mc_coverage"],
            "mc_acc": metrics["mc_acc"],
        }
        rows.append(row)

        # console summary（保持你之前那种风格）
        print(
            f"  n={row['n']} | "
            f"SoftF1={row['soft_f1'] if not np.isnan(row['soft_f1']) else 'NA'} | "
            f"Sim={row['semantic_similarity'] if not np.isnan(row['semantic_similarity']) else 'NA'} | "
            f"LenAcc={row['lenient_acc'] if not np.isnan(row['lenient_acc']) else 'NA'} | "
            f"MCcov={row['mc_coverage']:.3f} | "
            f"MCacc={row['mc_acc'] if not np.isnan(row['mc_acc']) else 'NA'}"
        )
        print()

    if not rows:
        print("No existing files were evaluated. (All expected outputs missing?)")
        return

    # write CSV
    fieldnames = list(rows[0].keys())
    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for row in rows:
            w.writerow(row)

    print(f"\n✅ Summary CSV written to: {args.out_csv}")
    print("Columns include: Soft-F1 / Similarity / Judge(Strict&Lenient) / MC coverage & MC acc\n")


if __name__ == "__main__":
    main()
