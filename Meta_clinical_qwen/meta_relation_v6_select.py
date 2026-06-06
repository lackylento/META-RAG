# -*- coding: utf-8 -*-
from __future__ import annotations

import csv
import json
import re
from collections import Counter
from pathlib import Path


INPUT_FILE = "llama_evidence_case_relation_v6_mmlu2.jsonl"
OUTPUT_FILE = "llama_evidence_E_processed_relation_v6.jsonl"

STOPWORDS = {
    "patient", "patients", "with", "without", "after", "before", "during", "from", "this",
    "that", "were", "was", "are", "and", "the", "for", "what", "which", "when", "where",
    "question", "diagnosis", "treatment", "clinical", "hospital", "course", "history",
    "summary", "information", "follow", "followup", "specified", "reported", "showed",
}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def write_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def txt(ev, key):
    val = ev.get(key, "")
    return " ".join(map(str, val)) if isinstance(val, list) else str(val or "")


def title(ev):
    return txt(ev, "article_title")[:220]


def tokens(s):
    return {
        t for t in re.findall(r"[a-z0-9][a-z0-9\-]{3,}", str(s or "").lower())
        if t not in STOPWORDS and not t.isdigit()
    }


def pico(row, ev):
    q = tokens(row.get("question", ""))
    e = tokens(title(ev) + " " + txt(ev, "abstract_text") + " " + txt(ev, "mesh_headings"))
    if not q or not e:
        return 0.0
    return min(1.0, len(q & e) / max(6, min(30, len(q))))


def year(ev):
    raw = " ".join(str(v) for k, v in ev.items() if any(x in k.lower() for x in ("date", "year", "pub")))
    m = re.search(r"(19|20)\d{2}", raw)
    return int(m.group(0)) if m else None


def pub_group(ev):
    lo = txt(ev, "publication_type").lower()
    if "systematic" in lo or "meta-analysis" in lo or "meta analysis" in lo:
        return "systematic_review_meta_analysis"
    if "randomized" in lo or "randomised" in lo or "clinical trial" in lo or "controlled trial" in lo:
        return "rct_clinical_trial"
    if "guideline" in lo:
        return "guideline"
    if "review" in lo:
        return "review"
    if "cohort" in lo or "case-control" in lo or "cross-sectional" in lo or "observational" in lo:
        return "observational"
    if "case report" in lo:
        return "case_report"
    return "unknown" if not lo else lo[:60]


def fnum(v):
    try:
        return float(v)
    except Exception:
        return 0.0


def base(ev):
    return fnum(ev.get("reliability_score", ev.get("final_score", ev.get("level_score", 0))))


def relation(ev):
    raw = str(ev.get("case_relation_v6", ev.get("comparison_result", ""))).lower()
    if "contradict" in raw:
        return "contradicts"
    if "support" in raw:
        return "supports"
    if "background" in raw:
        return "background"
    return "irrelevant"


def recency(ev):
    y = year(ev)
    if not y:
        return 0.0
    return 0.5 if y >= 2020 else 0.25 if y >= 2015 else -0.2 if y < 2005 else 0.0


def pub_bonus(ev):
    return {
        "systematic_review_meta_analysis": 1.0,
        "rct_clinical_trial": 0.85,
        "guideline": 0.85,
        "review": 0.4,
        "observational": 0.3,
        "case_report": -0.1,
    }.get(pub_group(ev), 0.0)


def score(row, ev):
    rel = relation(ev)
    rel_bonus = {"supports": 1.0, "contradicts": 0.75, "background": 0.25, "irrelevant": -0.8}[rel]
    return 2.2 * pico(row, ev) + 0.5 * base(ev) + pub_bonus(ev) + recency(ev) + rel_bonus


def add(selected, ev, seen):
    key = title(ev).strip().lower()
    if key and key in seen:
        return False
    if key:
        seen.add(key)
    selected.append(ev)
    return True


def select(row, topk=5):
    evs = [ev for ev in row.get("retrieved_info", []) if isinstance(ev, dict)]
    for rank, ev in enumerate(evs):
        ev["relation_v6_label"] = relation(ev)
        ev["relation_v6_pico_similarity"] = round(pico(row, ev), 6)
        ev["relation_v6_score"] = round(score(row, ev), 6)
        ev["relation_v6_pub_group"] = pub_group(ev)
        ev["relation_v6_year"] = year(ev)
        ev["relation_v6_original_rank"] = rank
    selected, seen = [], set()
    pools = {
        "supports": [ev for ev in evs if relation(ev) == "supports"],
        "contradicts": [ev for ev in evs if relation(ev) == "contradicts"],
        "background": [ev for ev in evs if relation(ev) == "background"],
        "irrelevant": [ev for ev in evs if relation(ev) == "irrelevant"],
    }
    for role, pool in [
        ("support_or_best_applicable", pools["supports"] or pools["background"] or evs),
        ("counter_or_cautionary", pools["contradicts"]),
        ("pico_close_background", pools["background"]),
    ]:
        for ev in sorted(pool, key=lambda x: score(row, x), reverse=True):
            if add(selected, ev, seen):
                ev["relation_v6_role"] = role
                break
    high = {"systematic_review_meta_analysis", "rct_clinical_trial", "guideline", "review", "observational"}
    high_pool = [ev for ev in evs if pub_group(ev) in high and pico(row, ev) >= 0.06 and relation(ev) != "irrelevant"]
    for ev in sorted(high_pool, key=lambda x: score(row, x), reverse=True):
        if add(selected, ev, seen):
            ev["relation_v6_role"] = "pico_plausible_higher_level"
            break
    all_sorted = sorted(evs, key=lambda x: score(row, x), reverse=True)
    for ev in all_sorted:
        if len(selected) >= topk:
            break
        add(selected, ev, seen)
    selected_keys = {title(ev).strip().lower() for ev in selected}
    row["retrieved_info"] = selected + [ev for ev in all_sorted if title(ev).strip().lower() not in selected_keys]
    row["relation_v6_note"] = "case/PICO-aware evidence relation + balanced support/counter/background selection"
    return row


def summarize(rows, topk=5):
    evs = []
    for row in rows:
        evs.extend(row.get("retrieved_info", [])[:topk])
    rel = Counter(relation(ev) for ev in evs)
    pub = Counter(pub_group(ev) for ev in evs)
    ys = [year(ev) for ev in evs]
    ys = [y for y in ys if y]
    high = sum(pub[t] for t in ("systematic_review_meta_analysis", "rct_clinical_trial", "guideline"))
    return [{
        "cases": len(rows),
        "topk": topk,
        "evidence_items": len(evs),
        "high_level_type_rate": round(high / len(evs), 4) if evs else 0,
        "case_report_rate": round(pub["case_report"] / len(evs), 4) if evs else 0,
        "recent_2020plus_rate": round(sum(y >= 2020 for y in ys) / len(ys), 4) if ys else 0,
        "relation_counts": json.dumps(rel, ensure_ascii=False),
        "pub_counts": json.dumps(pub, ensure_ascii=False),
    }]


def main():
    rows = read_jsonl(INPUT_FILE)
    rows = [select(row) for row in rows]
    write_jsonl(OUTPUT_FILE, rows)
    write_csv(Path("relation_v6_outputs") / "relation_v6_top5_summary.csv", summarize(rows))
    print(f"[Done] {INPUT_FILE} -> {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
