import json
from collections import defaultdict

# -------- 可调参数 --------
TOP_K_HIGH_SCORE = 6          # 先保留多少篇“高分文献”
LEVEL_PENALTY    = -0.4       # final_score 惩罚系数
# --------------------------

def process_retrieved_info(entry):
    """保留 ≥TOP_K_HIGH_SCORE 篇高分文献，并且把所有非 supports/contradicts 的文献
       （包含真正的 'irrelevant'、缺失字段、奇怪缩写诸如 'Nnnn' 等）统统补回去。"""
    retrieved_info      = entry["retrieved_info"]
    level_change_scores = entry["level_change_score"]
    if not retrieved_info:
        return

    # ---------- 分类 ----------
    grouped_docs   = defaultdict(list)   # supports / contradicts
    irrelevant_docs = []                 # 其它全部算 irrelevant
    for idx, doc in enumerate(retrieved_info):
        comp_raw = doc.get("comparison_result", "")
        comp     = comp_raw.split()[0].lower() if comp_raw else ""
        if comp in ("supports", "contradicts"):
            grouped_docs[comp].append((doc, level_change_scores[idx]))
        else:
            irrelevant_docs.append((doc, level_change_scores[idx]))

    # ---------- 选主组 ----------
    first_doc_reliability = retrieved_info[0].get("reliability_score", 0.0)
    contradicts_score = sum(d["reliability_score"] for d, _ in grouped_docs.get("contradicts", []))
    supports_score    = first_doc_reliability + \
                        sum(d["reliability_score"] for d, _ in grouped_docs.get("supports", []))

    if contradicts_score >= supports_score and grouped_docs.get("contradicts"):
        selected_group = grouped_docs["contradicts"].copy()
    else:
        # “首篇文献”始终保留
        selected_group = [(retrieved_info[0], level_change_scores[0])] + grouped_docs.get("supports", [])

    # 把所有 irrelevant 并入
    selected_group += irrelevant_docs

    # ---------- 打分&排序 ----------
    for doc, lvl in selected_group:
        doc["final_score"] = doc["reliability_score"] + LEVEL_PENALTY * lvl

    selected_group.sort(key=lambda x: x[0]["final_score"], reverse=True)

    # ---------- ① 先取高分文献 ----------
    top_docs = [doc for doc, _ in selected_group[:TOP_K_HIGH_SCORE]]

    # ---------- ② 再把其余 irrelevant 全加回 ----------
    for doc, _ in irrelevant_docs:
        if doc not in top_docs:          # 避免重复
            top_docs.append(doc)

    entry["retrieved_info"] = top_docs


# ---------------- 主程序 ----------------
with open("llama_evidence_extro_mmlu2.jsonl", "r", encoding="utf-8") as f:
    data = [json.loads(line) for line in f]

for entry in data:
    process_retrieved_info(entry)

with open("llama_evidence_E_processed_mmlu2.jsonl", "w", encoding="utf-8") as f:
    for entry in data:
        f.write(json.dumps(entry, ensure_ascii=False) + "\n")
