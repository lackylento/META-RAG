import argparse
import csv
import json
import math
import re
from collections import Counter
from pathlib import Path


DEFAULT_DIRS = [
    "Meta_clinical",
    "Meta_clinical_Deep",
    "Meta_clinical_Mistral",
    "Meta_clinical_qwen",
    "Meta_clinical_qwen14",
    "Meta_clinical_qwen32",
    "Meta_MCQ_Deep",
]

INPUT_FILE = "llama_evidence_E_processed_mmlu2.jsonl"
OUTPUT_FILE = "llama_evidence_E_processed_quality_v1.jsonl"
OUTPUT_FILE_V2 = "llama_evidence_E_processed_quality_v2.jsonl"
OUTPUT_FILE_V3 = "llama_evidence_E_processed_meta_preserve_v3.jsonl"

STOPWORDS = {
    "patient", "patients", "with", "without", "after", "before", "during", "from", "this",
    "that", "were", "was", "are", "and", "the", "for", "what", "which", "when", "where",
    "question", "diagnosis", "treatment", "clinical", "hospital", "course", "history",
    "summary", "information", "follow", "followup", "specified", "reported", "showed",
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


def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def get_evidence(row):
    val = row.get("retrieved_info", [])
    return val if isinstance(val, list) else []


def pick(ev, names):
    if not isinstance(ev, dict):
        return ""
    for name in names:
        val = ev.get(name)
        if val not in (None, ""):
            return val
    return ""


def text_field(ev, names):
    raw = pick(ev, names)
    if isinstance(raw, list):
        return "; ".join(map(str, raw))
    return str(raw or "")


def title(ev):
    return text_field(ev, ["article_title", "title", "ArticleTitle"])[:220]


def abstract(ev):
    return text_field(ev, ["abstract_text", "abstract", "AbstractText"])[:900]


def pub_type_raw(ev):
    return text_field(
        ev,
        [
            "publication_type",
            "publication_types",
            "pub_type",
            "pub_types",
            "article_type",
            "article_types",
            "type",
        ],
    )


def pub_type_group(ev):
    lo = pub_type_raw(ev).lower()
    if "systematic" in lo or "meta-analysis" in lo or "meta analysis" in lo:
        return "systematic_review_meta_analysis"
    if "randomized" in lo or "randomised" in lo or "clinical trial" in lo or "controlled trial" in lo:
        return "rct_clinical_trial"
    if "practice guideline" in lo or "guideline" in lo:
        return "guideline"
    if "review" in lo:
        return "review"
    if "cohort" in lo or "case-control" in lo or "cross-sectional" in lo or "observational" in lo:
        return "observational"
    if "case report" in lo:
        return "case_report"
    if "letter" in lo or "editorial" in lo or "comment" in lo:
        return "editorial_letter_comment"
    if lo:
        return lo[:60]
    return "unknown"


def year(ev):
    vals = []
    if not isinstance(ev, dict):
        return None
    for k, v in ev.items():
        if any(s in k.lower() for s in ("date", "year", "pub")):
            vals.append(str(v))
    match = re.search(r"(19|20)\d{2}", " ".join(vals))
    return int(match.group(0)) if match else None


def as_float(val, default=0.0):
    try:
        return float(val)
    except Exception:
        return default


def base_score(ev):
    for key in ("final_score", "reliability_score", "level_change_score", "level_score"):
        if key in ev:
            return as_float(ev.get(key), 0.0)
    return 0.0


def publication_bonus(ev):
    group = pub_type_group(ev)
    return {
        "systematic_review_meta_analysis": 3.0,
        "rct_clinical_trial": 2.6,
        "guideline": 2.4,
        "review": 1.1,
        "observational": 0.7,
        "case_report": -0.35,
        "editorial_letter_comment": -0.8,
        "unknown": 0.0,
    }.get(group, 0.2)


def recency_bonus(ev):
    y = year(ev)
    if not y:
        return 0.0
    if y >= 2020:
        return 0.8
    if y >= 2015:
        return 0.35
    if y < 2005:
        return -0.3
    return 0.0


def reference_bonus(ev):
    ref = as_float(ev.get("reference_count"), 0.0) if isinstance(ev, dict) else 0.0
    return min(0.45, 0.08 * math.log1p(max(ref, 0.0)))


def consistency_bonus(ev):
    raw = str(ev.get("comparison_result") or ev.get("extro_result") or "").lower()
    if "support" in raw or "consistent" in raw:
        return 0.35
    if "contradict" in raw or "conflict" in raw:
        return -0.45
    if "irrelevant" in raw or "not applicable" in raw:
        return -0.55
    return 0.0


def quality_score(ev):
    return (
        base_score(ev)
        + publication_bonus(ev)
        + recency_bonus(ev)
        + reference_bonus(ev)
        + consistency_bonus(ev)
    )


def tokens(text):
    return {
        t
        for t in re.findall(r"[a-z0-9]+", str(text or "").lower())
        if len(t) >= 4 and t not in STOPWORDS
    }


def pico_tokens_from_question(text):
    text = str(text or "").lower()
    # Keep disease/intervention/outcome-like terms and suppress discharge-template words.
    return {
        t
        for t in re.findall(r"[a-z0-9][a-z0-9\-]{3,}", text)
        if t not in STOPWORDS and not t.isdigit()
    }


def relevance_score(row, ev):
    q_tokens = tokens(row.get("question", ""))
    if not q_tokens:
        return 0.0
    ev_tokens = tokens(title(ev) + " " + abstract(ev))
    if not ev_tokens:
        return -0.4
    overlap = len(q_tokens & ev_tokens)
    return min(1.5, overlap / 3.0) if overlap else -0.7


def pico_similarity(row, ev):
    q_tokens = pico_tokens_from_question(row.get("question", ""))
    ev_tokens = tokens(title(ev) + " " + abstract(ev) + " " + text_field(ev, ["mesh_headings"]))
    if not q_tokens or not ev_tokens:
        return 0.0
    overlap = len(q_tokens & ev_tokens)
    denom = max(6, min(len(q_tokens), 30))
    return min(1.0, overlap / denom)


def quality_score_v2(row, ev, original_rank):
    rank_prior = max(-1.2, 1.0 - 0.08 * original_rank)
    return (
        base_score(ev)
        + 0.65 * publication_bonus(ev)
        + 0.55 * recency_bonus(ev)
        + reference_bonus(ev)
        + consistency_bonus(ev)
        + relevance_score(row, ev)
        + rank_prior
    )


def meta_preserve_score(row, ev, original_rank):
    # v3 intentionally keeps META's logic: PICO closeness and evidence role are
    # stronger than publication type, so useful lower-score evidence can survive.
    rank_prior = max(-0.8, 0.75 - 0.05 * original_rank)
    return (
        2.4 * pico_similarity(row, ev)
        + 0.55 * base_score(ev)
        + 0.30 * publication_bonus(ev)
        + 0.65 * recency_bonus(ev)
        + 0.20 * reference_bonus(ev)
        + 0.20 * consistency_bonus(ev)
        + rank_prior
    )


def rerank_case(row):
    evs = [ev for ev in get_evidence(row) if isinstance(ev, dict)]
    for ev in evs:
        ev["quality_v1_score"] = round(quality_score(ev), 6)
        ev["quality_v1_pub_group"] = pub_type_group(ev)
        ev["quality_v1_year"] = year(ev)
    row["retrieved_info"] = sorted(
        evs,
        key=lambda ev: (
            ev.get("quality_v1_score", 0.0),
            publication_bonus(ev),
            recency_bonus(ev),
            base_score(ev),
        ),
        reverse=True,
    )
    row["quality_v1_note"] = "base score + explicit publication-type, recency, reference-count, consistency bonuses; no irrelevant add-back"
    return row


def rerank_case_v2(row):
    evs = [ev for ev in get_evidence(row) if isinstance(ev, dict)]
    seen = Counter()
    for rank, ev in enumerate(evs):
        key = title(ev).strip().lower()
        seen[key] += 1
        duplicate_penalty = 0.35 * (seen[key] - 1) if key else 0.0
        ev["quality_v2_score"] = round(quality_score_v2(row, ev, rank) - duplicate_penalty, 6)
        ev["quality_v2_pub_group"] = pub_type_group(ev)
        ev["quality_v2_year"] = year(ev)
        ev["quality_v2_original_rank"] = rank
    row["retrieved_info"] = sorted(
        evs,
        key=lambda ev: (
            ev.get("quality_v2_score", 0.0),
            -ev.get("quality_v2_original_rank", 9999),
        ),
        reverse=True,
    )
    row["quality_v2_note"] = "conservative rerank: reduced publication-type weight + lexical relevance + original-rank prior + duplicate penalty"
    return row


def add_unique(selected, ev, seen_titles):
    key = title(ev).strip().lower()
    if key and key in seen_titles:
        return False
    if key:
        seen_titles.add(key)
    selected.append(ev)
    return True


def rerank_case_v3(row, topk=5):
    evs = [ev for ev in get_evidence(row) if isinstance(ev, dict)]
    if not evs:
        row["retrieved_info"] = []
        return row

    for rank, ev in enumerate(evs):
        ev["meta_v3_score"] = round(meta_preserve_score(row, ev, rank), 6)
        ev["meta_v3_pico_similarity"] = round(pico_similarity(row, ev), 6)
        ev["meta_v3_pub_group"] = pub_type_group(ev)
        ev["meta_v3_year"] = year(ev)
        ev["meta_v3_original_rank"] = rank

    sorted_all = sorted(
        evs,
        key=lambda ev: (ev.get("meta_v3_score", 0.0), ev.get("meta_v3_pico_similarity", 0.0)),
        reverse=True,
    )
    selected = []
    seen_titles = set()

    # 1) Anchor: preserve the original top evidence as the reference position.
    add_unique(selected, evs[0], seen_titles)

    # 2) PICO-nearest evidence, even if it is not the highest publication type.
    pico_sorted = sorted(
        evs,
        key=lambda ev: (ev.get("meta_v3_pico_similarity", 0.0), base_score(ev)),
        reverse=True,
    )
    for ev in pico_sorted:
        if add_unique(selected, ev, seen_titles):
            break

    # 3) Best higher-level publication type among PICO-plausible evidence.
    high_groups = {"systematic_review_meta_analysis", "rct_clinical_trial", "guideline", "review", "observational"}
    for ev in sorted_all:
        if ev.get("meta_v3_pico_similarity", 0.0) >= 0.08 and pub_type_group(ev) in high_groups:
            if add_unique(selected, ev, seen_titles):
                break

    # 4) META-preserving counter/low-score slot: choose a PICO-close item from
    # lower final/reliability strata, not just a high-type article.
    base_vals = sorted(base_score(ev) for ev in evs)
    median_base = base_vals[len(base_vals) // 2] if base_vals else 0.0
    counter_pool = [
        ev
        for ev in evs
        if ev.get("meta_v3_pico_similarity", 0.0) >= 0.08
        and base_score(ev) <= median_base
    ]
    recent_counter_pool = [ev for ev in counter_pool if (year(ev) or 0) >= 2015]
    if recent_counter_pool:
        counter_pool = recent_counter_pool
    counter_pool.sort(
        key=lambda ev: (
            ev.get("meta_v3_pico_similarity", 0.0),
            recency_bonus(ev),
            ev.get("meta_v3_score", 0.0),
        ),
        reverse=True,
    )
    for ev in counter_pool:
        if add_unique(selected, ev, seen_titles):
            ev["meta_v3_role"] = "pico_close_lower_score_counter_slot"
            break

    # 5) Fill the remaining positions by balanced META score.
    for ev in sorted_all:
        if len(selected) >= topk:
            break
        add_unique(selected, ev, seen_titles)

    selected_keys = {title(ev).strip().lower() for ev in selected}
    rest = [ev for ev in sorted_all if title(ev).strip().lower() not in selected_keys]
    row["retrieved_info"] = selected + rest
    row["meta_v3_note"] = "META-preserving rerank: anchor + PICO-nearest + high-level plausible + PICO-close lower-score counter slot; publication type is secondary"
    return row


def summarize_rows(label, rows, topk=5):
    all_evs = []
    case_counts = []
    for row in rows:
        evs = get_evidence(row)[:topk]
        all_evs.extend(evs)
        case_counts.append(len(evs))
    years = [year(ev) for ev in all_evs]
    years = [y for y in years if y]
    types = Counter(pub_type_group(ev) for ev in all_evs)
    high_types = ("systematic_review_meta_analysis", "rct_clinical_trial", "guideline")
    high = sum(types[t] for t in high_types)
    case_reports = types["case_report"]
    recent = sum(1 for y in years if y >= 2020)
    return {
        "stage": label,
        "cases": len(rows),
        "topk": topk,
        "evidence_items": len(all_evs),
        "mean_evidence_per_case": round(sum(case_counts) / len(case_counts), 4) if case_counts else 0,
        "known_year_rate": round(len(years) / len(all_evs), 4) if all_evs else 0,
        "mean_year": round(sum(years) / len(years), 2) if years else "",
        "median_year": sorted(years)[len(years) // 2] if years else "",
        "recent_2020plus_rate": round(recent / len(years), 4) if years else "",
        "high_level_type_count": high,
        "high_level_type_rate": round(high / len(all_evs), 4) if all_evs else 0,
        "case_report_count": case_reports,
        "case_report_rate": round(case_reports / len(all_evs), 4) if all_evs else 0,
    }


def summarize_types(label, rows, topk=5):
    all_evs = []
    for row in rows:
        all_evs.extend(get_evidence(row)[:topk])
    total = len(all_evs)
    counts = Counter(pub_type_group(ev) for ev in all_evs)
    return [
        {
            "stage": label,
            "publication_type_group": group,
            "count": count,
            "rate": round(count / total, 4) if total else 0,
        }
        for group, count in counts.most_common()
    ]


def evidence_key(ev):
    return (title(ev).lower(), abstract(ev)[:160].lower(), pub_type_raw(ev).lower())


def changed_case_rows(original, reranked, score_key="quality_v1_score", max_rows=150):
    rows = []
    for idx, (old_row, new_row) in enumerate(zip(original, reranked)):
        old_top = get_evidence(old_row)[:5]
        new_top = get_evidence(new_row)[:5]
        old_high = sum(pub_type_group(ev) in {"systematic_review_meta_analysis", "rct_clinical_trial", "guideline"} for ev in old_top)
        new_high = sum(pub_type_group(ev) in {"systematic_review_meta_analysis", "rct_clinical_trial", "guideline"} for ev in new_top)
        old_case = sum(pub_type_group(ev) == "case_report" for ev in old_top)
        new_case = sum(pub_type_group(ev) == "case_report" for ev in new_top)
        overlap = len({evidence_key(ev) for ev in old_top} & {evidence_key(ev) for ev in new_top})
        if old_high == new_high and old_case == new_case and overlap == len(old_top):
            continue
        rows.append(
            {
                "case_index": idx,
                "old_high_level_top5": old_high,
                "new_high_level_top5": new_high,
                "old_case_report_top5": old_case,
                "new_case_report_top5": new_case,
                "top5_overlap": overlap,
                "question": str(old_row.get("question") or "")[:1200],
                "old_top5": " || ".join(
                    f"[{i}] {title(ev)} ({pub_type_group(ev)}, {year(ev) or 'NA'})"
                    for i, ev in enumerate(old_top, 1)
                ),
                "new_top5": " || ".join(
                    f"[{i}] {title(ev)} ({pub_type_group(ev)}, {year(ev) or 'NA'}, q={ev.get(score_key, '')})"
                    for i, ev in enumerate(new_top, 1)
                ),
            }
        )
    rows.sort(
        key=lambda r: (
            r["new_high_level_top5"] - r["old_high_level_top5"],
            r["old_case_report_top5"] - r["new_case_report_top5"],
            -r["top5_overlap"],
        ),
        reverse=True,
    )
    return rows[:max_rows]


def run_one(base_dir, topk=5):
    base = Path(base_dir)
    src = base / INPUT_FILE
    original = read_jsonl(src)
    if not original:
        print(f"[Skip] {base}: missing or empty {INPUT_FILE}")
        return None
    reranked = [rerank_case(json.loads(json.dumps(row, ensure_ascii=False))) for row in original]
    reranked_v2 = [rerank_case_v2(json.loads(json.dumps(row, ensure_ascii=False))) for row in original]
    reranked_v3 = [rerank_case_v3(json.loads(json.dumps(row, ensure_ascii=False)), topk) for row in original]
    write_jsonl(base / OUTPUT_FILE, reranked)
    write_jsonl(base / OUTPUT_FILE_V2, reranked_v2)
    write_jsonl(base / OUTPUT_FILE_V3, reranked_v3)

    out = base / "quality_rerank_outputs"
    summary = [
        summarize_rows("applicability_original", original, topk),
        summarize_rows("quality_v1", reranked, topk),
        summarize_rows("quality_v2", reranked_v2, topk),
        summarize_rows("meta_preserve_v3", reranked_v3, topk),
    ]
    type_rows = (
        summarize_types("applicability_original", original, topk)
        + summarize_types("quality_v1", reranked, topk)
        + summarize_types("quality_v2", reranked_v2, topk)
        + summarize_types("meta_preserve_v3", reranked_v3, topk)
    )
    write_csv(out / f"quality_v1_top{topk}_summary.csv", summary)
    write_csv(out / f"quality_v1_top{topk}_publication_types.csv", type_rows)
    write_csv(out / "quality_v1_changed_case_review.csv", changed_case_rows(original, reranked, "quality_v1_score"))
    write_csv(out / "quality_v2_changed_case_review.csv", changed_case_rows(original, reranked_v2, "quality_v2_score"))
    write_csv(out / "meta_preserve_v3_changed_case_review.csv", changed_case_rows(original, reranked_v3, "meta_v3_score"))
    print(f"[Done] {base}: {INPUT_FILE} -> {OUTPUT_FILE}, {OUTPUT_FILE_V2}, {OUTPUT_FILE_V3}")
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="/home/mzsun/META")
    ap.add_argument("--dirs", nargs="*", default=DEFAULT_DIRS)
    ap.add_argument("--topk", type=int, default=5)
    args = ap.parse_args()

    all_rows = []
    for name in args.dirs:
        if "meval" in name.lower():
            continue
        base = Path(args.root) / name
        summary = run_one(base, args.topk)
        if summary:
            for row in summary:
                row = dict(row)
                row["experiment_dir"] = name
                all_rows.append(row)
    write_csv(Path(args.root) / "quality_rerank_outputs" / f"quality_v1_all_dirs_top{args.topk}_summary.csv", all_rows)


if __name__ == "__main__":
    main()
