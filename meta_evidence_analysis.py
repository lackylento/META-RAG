import argparse
import csv
import json
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


STAGES = [
    ("retrieved", "llama_evidence_processed_final3.jsonl"),
    ("reliability", "llama_evidence_processed_level_mmlu2.jsonl"),
    ("heterogeneity", "llama_evidence_heterogeneity_mmlu2.jsonl"),
    ("final", "llama_evidence_E_processed_mmlu2.jsonl"),
]

RUNS = {
    "direct": "llama_generation_base1_final3_temp0.5.jsonl",
    "sim_evi_k1": "llama_generation_evidence_base2_mmlu_1.jsonl",
    "self_evi_k1": "llama_generation_evidence_base3_mmlu_1.jsonl",
    "meta_k1": "llama_rag_generation_evidence_1.jsonl",
    "meta_k2": "llama_rag_generation_evidence_2.jsonl",
}


def read_jsonl(path, limit=0):
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            if limit and len(rows) >= limit:
                break
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def pick(obj, names):
    if not isinstance(obj, dict):
        return ""
    for name in names:
        if name in obj and obj[name] not in (None, ""):
            return obj[name]
    return ""


def evidence_list(row):
    for key in ("retrieved_info", "used_evidences", "evidences", "evidence"):
        val = row.get(key)
        if isinstance(val, list):
            return val
    return []


def normalize_type(text):
    text = str(text or "").strip()
    if not text:
        return "Unknown"
    if isinstance(text, list):
        text = "; ".join(map(str, text))
    lo = text.lower()
    if "systematic" in lo or "meta-analysis" in lo or "meta analysis" in lo:
        return "Systematic review/meta-analysis"
    if "randomized" in lo or "randomised" in lo or "clinical trial" in lo or "controlled trial" in lo:
        return "RCT/clinical trial"
    if "review" in lo:
        return "Review"
    if "case report" in lo or "case reports" in lo:
        return "Case report"
    if "observational" in lo or "cohort" in lo or "case-control" in lo or "cross-sectional" in lo:
        return "Observational"
    return text[:80]


def get_pub_type(ev):
    if not isinstance(ev, dict):
        return "Unknown"
    raw = pick(ev, [
        "publication_type",
        "publication_types",
        "pub_type",
        "pub_types",
        "article_type",
        "article_types",
        "type",
        "PublicationTypeList",
    ])
    if isinstance(raw, list):
        raw = "; ".join(map(str, raw))
    return normalize_type(raw)


def get_year(ev):
    if not isinstance(ev, dict):
        return None
    raw = pick(ev, [
        "year",
        "pub_year",
        "publication_year",
        "date",
        "pub_date",
        "publication_date",
        "article_date",
    ])
    m = re.search(r"(19|20)\d{2}", str(raw or ""))
    if m:
        return int(m.group(0))
    blob = " ".join(str(ev.get(k, "")) for k in ev.keys() if "date" in k.lower() or "year" in k.lower())
    m = re.search(r"(19|20)\d{2}", blob)
    return int(m.group(0)) if m else None


def score_value(ev):
    if not isinstance(ev, dict):
        return []
    vals = []
    for k, v in ev.items():
        lk = k.lower()
        if "score" in lk or "level" in lk or "reliability" in lk:
            try:
                vals.append((k, float(v)))
            except Exception:
                pass
    return vals


def title(ev):
    return str(pick(ev, ["article_title", "title", "ArticleTitle"]) or "")[:220]


def abstract(ev):
    return str(pick(ev, ["abstract_text", "abstract", "AbstractText"]) or "")[:1200]


def summarize_stage(base_dir, out_dir):
    rows = []
    type_rows = []
    year_rows = []
    for stage, filename in STAGES:
        path = base_dir / filename
        if not path.exists():
            continue
        cases = read_jsonl(path)
        evs = []
        for case in cases:
            evs.extend(evidence_list(case))
        type_counts = Counter(get_pub_type(ev) for ev in evs)
        years = [get_year(ev) for ev in evs]
        years = [y for y in years if y]
        high = sum(type_counts[t] for t in type_counts if t in {"Systematic review/meta-analysis", "RCT/clinical trial"})
        rows.append({
            "stage": stage,
            "file": filename,
            "cases": len(cases),
            "evidence_items": len(evs),
            "mean_evidence_per_case": round(len(evs) / len(cases), 4) if cases else 0,
            "known_year_rate": round(len(years) / len(evs), 4) if evs else 0,
            "mean_year": round(sum(years) / len(years), 2) if years else "",
            "median_year": sorted(years)[len(years) // 2] if years else "",
            "systematic_or_rct_count": high,
            "systematic_or_rct_rate": round(high / len(evs), 4) if evs else 0,
        })
        for typ, n in type_counts.most_common():
            type_rows.append({"stage": stage, "publication_type_group": typ, "count": n, "rate": round(n / len(evs), 4) if evs else 0})
        for bucket, n in Counter((y // 5) * 5 for y in years).most_common():
            year_rows.append({"stage": stage, "year_bucket": f"{bucket}-{bucket+4}", "count": n})

    write_csv(out_dir / "publication_stage_summary.csv", rows)
    write_csv(out_dir / "publication_type_distribution.csv", type_rows)
    write_csv(out_dir / "publication_year_distribution.csv", year_rows)


def output_sampling_packet(base_dir, out_dir, n_cases, seed):
    random.seed(seed)
    final_file = base_dir / "llama_evidence_E_processed_mmlu2.jsonl"
    if not final_file.exists():
        final_file = base_dir / "llama_evidence_heterogeneity_mmlu2.jsonl"
    cases = read_jsonl(final_file)
    sampled = random.sample(cases, min(n_cases, len(cases)))
    rows = []
    for i, case in enumerate(sampled):
        evs = evidence_list(case)[:5]
        for rank, ev in enumerate(evs, 1):
            rows.append({
                "sample_id": i,
                "evidence_rank": rank,
                "question": str(case.get("question", ""))[:1200],
                "gold_answer": str(case.get("gold_answer") or case.get("goldoption") or case.get("answer") or "")[:800],
                "article_title": title(ev),
                "abstract": abstract(ev),
                "publication_type_auto": get_pub_type(ev),
                "publication_year_auto": get_year(ev) or "",
                "score_fields": "; ".join(f"{k}={v}" for k, v in score_value(ev)[:8]),
                "PICO_match_0_2": "",
                "study_quality_0_2": "",
                "conclusion_consistency_minus1_1": "",
                "applicability_0_2": "",
                "keep_for_generation_yes_no": "",
                "annotator_notes": "",
            })
    write_csv(out_dir / "manual_evidence_review_packet.csv", rows)
    rubric = (
        "Manual evidence review rubric\n"
        "PICO_match_0_2: 0 no match, 1 partial match, 2 patient/problem/intervention/outcome mostly match.\n"
        "study_quality_0_2: 0 weak evidence such as unrelated/case-only/unclear, 1 moderate observational/review, 2 RCT/systematic review/guideline or strong direct study.\n"
        "conclusion_consistency_minus1_1: -1 contradicts expected answer/other strong evidence, 0 unclear/irrelevant, 1 supports.\n"
        "applicability_0_2: 0 not applicable to patient context, 1 partial/general background, 2 directly applicable.\n"
        "keep_for_generation_yes_no: whether a medical-background reviewer would pass this evidence to the generator.\n"
    )
    (out_dir / "manual_evidence_review_rubric.txt").write_text(rubric, encoding="utf-8")


def extract_answer(row):
    return str(row.get("prediction") or row.get("answer") or "")


def extract_gold(row):
    return str(row.get("gold_answer") or row.get("goldoption") or row.get("gold") or "")


def token_f1(pred, gold):
    p = re.findall(r"[a-z0-9]+", pred.lower())
    g = re.findall(r"[a-z0-9]+", gold.lower())
    if not p or not g:
        return 0.0
    pc, gc = Counter(p), Counter(g)
    overlap = sum((pc & gc).values())
    prec = overlap / len(p)
    rec = overlap / len(g)
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def case_level_candidates(base_dir, out_dir):
    data = {}
    for mode, filename in RUNS.items():
        path = base_dir / filename
        if path.exists():
            data[mode] = read_jsonl(path)
    if "direct" not in data:
        return
    n = min(len(v) for v in data.values())
    rows = []
    for i in range(n):
        gold = extract_gold(data["direct"][i])
        scores = {mode: token_f1(extract_answer(rows_i[i]), gold) for mode, rows_i in data.items()}
        best_meta = max((scores.get("meta_k1", -1), "meta_k1"), (scores.get("meta_k2", -1), "meta_k2"))
        best_base = max(scores.get("direct", -1), scores.get("sim_evi_k1", -1), scores.get("self_evi_k1", -1))
        if best_meta[0] - best_base >= 0.12:
            meta_row = data[best_meta[1]][i]
            evs = evidence_list(meta_row)[:3]
            rows.append({
                "case_index": i,
                "meta_mode": best_meta[1],
                "meta_token_f1": round(best_meta[0], 4),
                "best_baseline_token_f1": round(best_base, 4),
                "gain": round(best_meta[0] - best_base, 4),
                "question": str(meta_row.get("question") or data["direct"][i].get("question") or "")[:1800],
                "gold_answer": gold[:1000],
                "direct_answer": extract_answer(data["direct"][i])[:1000],
                "sim_evi_answer": extract_answer(data.get("sim_evi_k1", [{}])[i])[:1000] if "sim_evi_k1" in data else "",
                "self_evi_answer": extract_answer(data.get("self_evi_k1", [{}])[i])[:1000] if "self_evi_k1" in data else "",
                "meta_answer": extract_answer(meta_row)[:1000],
                "top_evidence_titles": " || ".join(title(ev) for ev in evs),
                "top_evidence_types": " || ".join(get_pub_type(ev) for ev in evs),
                "top_evidence_years": " || ".join(str(get_year(ev) or "") for ev in evs),
            })
    rows.sort(key=lambda x: x["gain"], reverse=True)
    write_csv(out_dir / "case_level_improvement_candidates.csv", rows[:80])


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".")
    ap.add_argument("--out_dir", default="analysis_outputs")
    ap.add_argument("--sample_cases", type=int, default=60)
    ap.add_argument("--seed", type=int, default=13)
    args = ap.parse_args()
    base_dir = Path(args.base_dir)
    out_dir = Path(args.out_dir)
    summarize_stage(base_dir, out_dir)
    output_sampling_packet(base_dir, out_dir, args.sample_cases, args.seed)
    case_level_candidates(base_dir, out_dir)
    print(f"[Done] wrote outputs to {out_dir}")


if __name__ == "__main__":
    main()
