import argparse
import csv
import json
import math
import os
import random
import re
from collections import Counter, defaultdict
from pathlib import Path


METHOD_FILES = {
    "direct": "llama_generation_base1_final3_temp0.5.jsonl",
    "sim_k1": "llama_generation_evidence_base2_mmlu_1.jsonl",
    "sim_k2": "llama_generation_evidence_base2_mmlu_2.jsonl",
    "self_k1": "llama_generation_evidence_base3_mmlu_1.jsonl",
    "self_k2": "llama_generation_evidence_base3_mmlu_2.jsonl",
    "meta_k1": "llama_rag_generation_evidence_1.jsonl",
    "meta_k2": "llama_rag_generation_evidence_2.jsonl",
    "meta_k3": "llama_rag_generation_evidence_3.jsonl",
}

EVIDENCE_STAGE_FILES = {
    "retrieved": "llama_evidence_processed_final3.jsonl",
    "level": "llama_evidence_processed_level_mmlu2.jsonl",
    "heterogeneity": "llama_evidence_heterogeneity_mmlu2.jsonl",
    "applicability": "llama_evidence_E_processed_mmlu2.jsonl",
}


def read_jsonl(path):
    rows = []
    if not path.exists():
        return rows
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                pass
    return rows


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def is_dict(x):
    return isinstance(x, dict)


def pick(obj, names):
    if not is_dict(obj):
        return ""
    for name in names:
        if name in obj and obj[name] not in (None, ""):
            return obj[name]
    return ""


def get_evidence(row):
    if not is_dict(row):
        return []
    for key in ("used_evidences", "used_evidence", "retrieved_info", "evidence", "evidences"):
        val = row.get(key)
        if isinstance(val, list):
            return val
    return []


def title(ev):
    if not is_dict(ev):
        return str(ev)[:180]
    return str(pick(ev, ["article_title", "title", "ArticleTitle"]) or "")[:220]


def abstract(ev):
    if not is_dict(ev):
        return ""
    return str(pick(ev, ["abstract_text", "abstract", "AbstractText"]) or "")[:900]


def pub_type_raw(ev):
    if not is_dict(ev):
        return ""
    raw = pick(ev, [
        "publication_type",
        "publication_types",
        "pub_type",
        "pub_types",
        "article_type",
        "article_types",
        "type",
    ])
    if isinstance(raw, list):
        raw = "; ".join(map(str, raw))
    return str(raw or "")


def pub_type_group(ev):
    raw = pub_type_raw(ev)
    lo = raw.lower()
    if "systematic" in lo or "meta-analysis" in lo or "meta analysis" in lo:
        return "systematic_review_meta_analysis"
    if "randomized" in lo or "randomised" in lo or "clinical trial" in lo or "controlled trial" in lo:
        return "rct_clinical_trial"
    if "practice guideline" in lo or "guideline" in lo:
        return "guideline"
    if "review" in lo:
        return "review"
    if "case report" in lo:
        return "case_report"
    if "cohort" in lo or "case-control" in lo or "cross-sectional" in lo or "observational" in lo:
        return "observational"
    if raw:
        return raw[:60]
    return "unknown"


def year(ev):
    if not is_dict(ev):
        return None
    vals = []
    for k, v in ev.items():
        if any(s in k.lower() for s in ("date", "year", "pub")):
            vals.append(str(v))
    raw = " ".join(vals)
    m = re.search(r"(19|20)\d{2}", raw)
    return int(m.group(0)) if m else None


def numeric_scores(ev):
    if not is_dict(ev):
        return {}
    out = {}
    for k, v in ev.items():
        lk = k.lower()
        if any(s in lk for s in ("score", "level", "reliability", "extrap", "contribution")):
            try:
                out[k] = float(v)
            except Exception:
                pass
    return out


def answer_text(row):
    return str(row.get("prediction") or row.get("answer") or row.get("output") or "")


def gold_text(row):
    return str(row.get("gold_answer") or row.get("goldoption") or row.get("gold") or "")


def toks(s):
    return re.findall(r"[a-z0-9]+", str(s or "").lower())


def token_f1(pred, gold):
    p, g = Counter(toks(pred)), Counter(toks(gold))
    if not p or not g:
        return 0.0
    ov = sum((p & g).values())
    prec = ov / sum(p.values())
    rec = ov / sum(g.values())
    return 2 * prec * rec / (prec + rec) if prec + rec else 0.0


def summarize_selected_outputs(base, out_dir):
    rows = []
    type_rows = []
    score_rows = []
    for method, fname in METHOD_FILES.items():
        data = read_jsonl(base / fname)
        if not data:
            continue
        all_evs = []
        case_counts = []
        for case in data:
            evs = get_evidence(case)
            case_counts.append(len(evs))
            all_evs.extend(evs)
        years = [year(ev) for ev in all_evs]
        years = [y for y in years if y]
        types = Counter(pub_type_group(ev) for ev in all_evs)
        high = sum(types[k] for k in ("systematic_review_meta_analysis", "rct_clinical_trial", "guideline"))
        recent = sum(1 for y in years if y >= 2020)
        rows.append({
            "method": method,
            "file": fname,
            "cases": len(data),
            "evidence_items": len(all_evs),
            "mean_evidence_per_case": round(sum(case_counts) / len(case_counts), 4) if case_counts else 0,
            "median_evidence_per_case": sorted(case_counts)[len(case_counts) // 2] if case_counts else 0,
            "known_year_rate": round(len(years) / len(all_evs), 4) if all_evs else 0,
            "mean_year": round(sum(years) / len(years), 2) if years else "",
            "median_year": sorted(years)[len(years) // 2] if years else "",
            "recent_2020plus_rate": round(recent / len(years), 4) if years else "",
            "high_level_type_count": high,
            "high_level_type_rate": round(high / len(all_evs), 4) if all_evs else 0,
        })
        for typ, n in types.most_common():
            type_rows.append({
                "method": method,
                "publication_type_group": typ,
                "count": n,
                "rate": round(n / len(all_evs), 4) if all_evs else 0,
            })
        nums = defaultdict(list)
        for ev in all_evs:
            for k, v in numeric_scores(ev).items():
                nums[k].append(v)
        for k, vals in nums.items():
            score_rows.append({
                "method": method,
                "score_field": k,
                "n": len(vals),
                "mean": round(sum(vals) / len(vals), 4),
                "median": sorted(vals)[len(vals) // 2],
                "min": min(vals),
                "max": max(vals),
            })
    write_csv(out_dir / "selected_output_evidence_summary.csv", rows)
    write_csv(out_dir / "selected_output_publication_types.csv", type_rows)
    write_csv(out_dir / "selected_output_score_fields.csv", score_rows)


def summarize_evidence_stages_topk(base, out_dir, topk=5):
    rows = []
    type_rows = []
    for stage, fname in EVIDENCE_STAGE_FILES.items():
        data = read_jsonl(base / fname)
        if not data:
            continue
        all_evs = []
        for case in data:
            evs = get_evidence(case)
            all_evs.extend(evs[:topk])
        years = [year(ev) for ev in all_evs]
        years = [y for y in years if y]
        types = Counter(pub_type_group(ev) for ev in all_evs)
        high = sum(types[k] for k in ("systematic_review_meta_analysis", "rct_clinical_trial", "guideline"))
        recent = sum(1 for y in years if y >= 2020)
        rows.append({
            "stage": stage,
            "file": fname,
            "cases": len(data),
            "topk": topk,
            "evidence_items": len(all_evs),
            "known_year_rate": round(len(years) / len(all_evs), 4) if all_evs else 0,
            "mean_year": round(sum(years) / len(years), 2) if years else "",
            "median_year": sorted(years)[len(years) // 2] if years else "",
            "recent_2020plus_rate": round(recent / len(years), 4) if years else "",
            "high_level_type_count": high,
            "high_level_type_rate": round(high / len(all_evs), 4) if all_evs else 0,
        })
        for typ, n in types.most_common():
            type_rows.append({"stage": stage, "publication_type_group": typ, "count": n, "rate": round(n / len(all_evs), 4) if all_evs else 0})
    write_csv(out_dir / f"stage_top{topk}_evidence_summary.csv", rows)
    write_csv(out_dir / f"stage_top{topk}_publication_types.csv", type_rows)


def case_improvement_with_evidence(base, out_dir):
    data = {m: read_jsonl(base / f) for m, f in METHOD_FILES.items()}
    data = {m: rows for m, rows in data.items() if rows}
    meta_methods = [m for m in data if m.startswith("meta")]
    base_methods = [m for m in data if not m.startswith("meta")]
    if not meta_methods or not base_methods:
        return
    n = min(len(rows) for rows in data.values())
    rows = []
    for i in range(n):
        gold = gold_text(next(iter(data.values()))[i])
        if not gold:
            gold = gold_text(data[base_methods[0]][i])
        scores = {m: token_f1(answer_text(data[m][i]), gold) for m in data}
        best_meta = max(meta_methods, key=lambda m: scores[m])
        best_base = max(base_methods, key=lambda m: scores[m])
        gain = scores[best_meta] - scores[best_base]
        if gain < 0.10:
            continue
        evs = get_evidence(data[best_meta][i])[:5]
        evidence_blob = []
        for rank, ev in enumerate(evs, 1):
            evidence_blob.append(f"[{rank}] {title(ev)} ({pub_type_group(ev)}, {year(ev) or 'NA'})")
        rows.append({
            "case_index": i,
            "best_meta": best_meta,
            "best_baseline": best_base,
            "meta_token_f1": round(scores[best_meta], 4),
            "baseline_token_f1": round(scores[best_base], 4),
            "gain": round(gain, 4),
            "question": str(data[best_meta][i].get("question") or data[best_base][i].get("question") or "")[:1600],
            "gold_answer": gold[:900],
            "baseline_answer": answer_text(data[best_base][i])[:900],
            "meta_answer": answer_text(data[best_meta][i])[:900],
            "meta_evidence_summary": " || ".join(evidence_blob),
            "review_decision_good_case_yes_no": "",
            "review_notes": "",
        })
    rows.sort(key=lambda r: r["gain"], reverse=True)
    write_csv(out_dir / "strict_case_improvement_review.csv", rows[:200])


def schema_report(base, out_dir):
    rows = []
    for label, fname in {**METHOD_FILES, **EVIDENCE_STAGE_FILES}.items():
        path = base / fname
        data = read_jsonl(path)
        if not data:
            continue
        first = data[0]
        evs = get_evidence(first)
        ev_keys = sorted(evs[0].keys()) if evs and isinstance(evs[0], dict) else []
        rows.append({
            "label": label,
            "file": fname,
            "rows": len(data),
            "top_keys": ";".join(sorted(first.keys())[:80]),
            "evidence_count_first": len(evs),
            "evidence_first_type": type(evs[0]).__name__ if evs else "",
            "evidence_keys_first": ";".join(ev_keys[:120]),
        })
    write_csv(out_dir / "schema_report.csv", rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_dir", default=".")
    ap.add_argument("--out_dir", default="strict_analysis_outputs")
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()
    base = Path(args.base_dir)
    out = Path(args.out_dir)
    schema_report(base, out)
    summarize_selected_outputs(base, out)
    summarize_evidence_stages_topk(base, out, args.topk)
    case_improvement_with_evidence(base, out)
    print(f"[Done] {base} -> {out}")


if __name__ == "__main__":
    main()
