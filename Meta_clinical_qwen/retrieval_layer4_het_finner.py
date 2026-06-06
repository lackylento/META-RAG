'''
jsonl_heterogeneity_filter.py
──────────────────────────────────────────────────────────────
从含多 claim 评判结果的 JSONL 文件中筛除“低质且制造分歧”的证据文献，保留原结构。

依赖：
    pip install "numpy<2" pandas==2.2.2 statsmodels scipy

使用：
    python jsonl_heterogeneity_filter.py
'''

import json
import numpy as np
import pandas as pd
from pathlib import Path
from typing import List
import warnings
from statsmodels.stats.meta_analysis import combine_effects

# Suppress divide-by-zero RuntimeWarnings from statsmodels
warnings.filterwarnings("ignore", category=RuntimeWarning, module="statsmodels\.stats\.meta_analysis")

# ───────────────── CONFIG ─────────────────────────────────
FILE_IN  = "llama_evidence_claim_alignment_mmlu2.jsonl"
FILE_OUT = "llama_evidence_heterogeneity_finner_mmlu2.jsonl"

QUAL_COL   = "reliability_score"   # 质量分列 (0–5)
QUAL_CUT   = 3.0                    # <3 判为低质
QUAL_MAX   = 5.0                    # 满分 (用于归一化)

VAR_CONST  = 4.0                    # 无 SE 时统一方差
MIN_KEEP   = 3                      # 每题最少保留文献数

# Q_contrib threshold multiplier: lower=>more deletions (e.g., 1.5)
QCONTRIB_MULT = 1.5                 # Q_contrib > 均值×2
# Leave-one-out tau2 reduction threshold: lower=>more deletions (e.g., 0.6)
TAU_REDUCT    = 0.6                # 删除后 τ² 下降≥50%
# ──────────────────────────────────────────────────────────

# 字段名配置：可根据 statsmodels 版本增补
THETA_ATTRS  = ("effect_random", "random_effect", "theta_random", "effect")
VAR_ATTRS    = ("var_random", "random_var", "tau2_random", "variance")
WEIGHT_ATTRS = ("weights_random", "random_weights", "weights_re")


def dl_meta(y: pd.Series, vi: pd.Series):
    """DerSimonian–Laird 随机效应合并，返回 (tau2, theta_re)"""
    res = combine_effects(y, vi, method_re="dl")

    # 旧版：tuple 解包
    if isinstance(res, tuple):
        _, _, theta_re, var_re, _, w_re = res
    else:
        d = res.__dict__
        # 提取 theta_re
        theta_re = None
        for a in THETA_ATTRS:
            if a in d:
                val = d[a]
                if isinstance(val, pd.Series):
                    theta_re = float(val.iloc[0])
                elif isinstance(val, (np.ndarray, list, tuple)):
                    theta_re = float(val[0])
                else:
                    theta_re = float(val)
                break
        # 提取 var_re
        var_re = None
        for a in VAR_ATTRS:
            if a in d:
                val = d[a]
                if isinstance(val, pd.Series):
                    var_re = float(val.iloc[0])
                elif isinstance(val, (np.ndarray, list, tuple)):
                    var_re = float(val[0])
                else:
                    var_re = float(val)
                break
        # 提取 w_re
        w_re = None
        for a in WEIGHT_ATTRS:
            if a in d:
                raw = d[a]
                if isinstance(raw, (pd.Series, list, tuple)):
                    w_re = np.asarray(raw)
                else:
                    w_re = raw
                break
        if theta_re is None or var_re is None or w_re is None:
            raise AttributeError(
                "CombineResults 缺少随机效应字段，请将属性名添加到 THETA_ATTRS/VAR_ATTRS/WEIGHT_ATTRS 中。"
                + f" 当前 keys: {list(d.keys())}"
            )
    tau2 = max(var_re - 1.0 / np.sum(w_re), 0)
    return tau2, theta_re


def label_to_y(val):
    val = str(val).lower()
    if val == "support":
        return 1
    if val == "oppose":
        return 0
    return np.nan


def explode_long(row: dict) -> pd.DataFrame:
    """将 retrieved_info 展开成长表: study_idx, letter, y, vi, quality"""
    records: List[dict] = []
    for idx, art in enumerate(row.get("retrieved_info", [])):
        q = art.get(QUAL_COL, np.nan)
        for letter in "ABCDE":
            outcome = art.get("claim_results", {}).get(f"claim_{letter}")
            y = label_to_y(outcome)
            if np.isnan(y):
                continue
            records.append({
                "study_idx": idx,
                "letter": letter,
                "y": y,
                "vi": VAR_CONST,
                QUAL_COL: q
            })
    return pd.DataFrame(records)


def analyse_claim(df: pd.DataFrame) -> List[int]:
    """对某条 claim 的文献列表做异质性分析，返回要删除的 study_idx"""
    if len(df) < 2:
        return []

    tau_dl, theta_dl = dl_meta(df.y, df.vi)
    df = df.assign(Q_contrib=(df.y - theta_dl) ** 2 / df.vi)

    tau_loo = []
    for i in df.index:
        sub = df.drop(i)
        tau_i, _ = dl_meta(sub.y, sub.vi)
        tau_loo.append(tau_i)
    df["tau_if_drop"] = tau_loo

    bad = df[
        (df[QUAL_COL] < QUAL_CUT) &
        ((df.Q_contrib > QCONTRIB_MULT * df.Q_contrib.mean()) |
         (df.tau_if_drop < TAU_REDUCT * tau_dl))
    ]

    return bad.study_idx.unique().tolist()


def process_row(row: dict):
    long_df = explode_long(row)
    if long_df.empty:
        return row, 0

    ans = row.get("answer", "").strip()
    if len(ans) > 1 and ans in row.get("options", []):
        idx = row["options"].index(ans)
        ans_letter = "ABCDE"[idx]
    else:
        ans_letter = ans[0] if ans else "A"

    to_drop = analyse_claim(long_df[long_df.letter == ans_letter])

    keep_flags = [i not in to_drop for i in range(len(row.get("retrieved_info", [])))]
    if sum(keep_flags) < MIN_KEEP:
        quals = [art.get(QUAL_COL, 0) for art in row.get("retrieved_info", [])]
        top_idx = np.argsort(quals)[-MIN_KEEP:]
        for i in top_idx:
            keep_flags[i] = True

    row["retrieved_info"] = [
        art for art, k in zip(row.get("retrieved_info", []), keep_flags) if k
    ]
    return row, keep_flags.count(False)


def main():
    if not Path(FILE_IN).exists():
        print(f"❌ 找不到 {FILE_IN}")
        return

    total_drop = 0
    with open(FILE_IN, encoding="utf-8") as fin, \
         open(FILE_OUT, "w", encoding="utf-8") as fout:
        for ln, line in enumerate(fin, 1):
            obj = json.loads(line)
            obj, dropped = process_row(obj)
            total_drop += dropped
            print(f"Q{ln}: 删除 {dropped} 篇，剩 {len(obj['retrieved_info'])} 篇")
            fout.write(json.dumps(obj, ensure_ascii=False) + "\n")

    print(f"\n✅ 完成，总共删除 {total_drop} 篇 → {FILE_OUT}")


if __name__ == "__main__":
    main()
