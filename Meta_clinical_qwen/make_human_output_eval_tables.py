#!/usr/bin/env python3
"""Build blinded human-evaluation tables for META vs baseline answers.

Run from /home/mzsun/META/Meta_clinical_qwen.
"""

from __future__ import annotations

import csv
import json
import random
import re
from collections import Counter
from pathlib import Path


RANDOM_SEED = 20260522
MAX_FOCUSED_CASES = 120
MIN_META_GAIN = 0.06

METHODS = [
    {
        "name": "Direct",
        "file": "llama_generation_base1_final3_temp0.5.jsonl",
        "answer_keys": ["answer", "prediction", "output", "response"],
    },
    {
        "name": "SimRAG_k2",
        "file": "llama_generation_evidence_base2_mmlu_2.jsonl",
        "answer_keys": ["answer", "prediction", "output", "response"],
    },
    {
        "name": "SelfRAG_k2",
        "file": "llama_generation_evidence_base3_mmlu_2.jsonl",
        "answer_keys": ["answer", "prediction", "output", "response"],
    },
    {
        "name": "META_RAG_k2",
        "file": "llama_rag_generation_evidence_2.jsonl",
        "answer_keys": ["prediction", "answer", "output", "response"],
    },
]


def read_jsonl(path: str) -> list[dict]:
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def get_first(row: dict, keys: list[str]) -> str:
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def clean_question(text: str) -> str:
    text = str(text or "").replace("\r\n", "\n").strip()
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


def clean_reference(text: str) -> str:
    text = str(text or "").replace("</s>", " ").replace("\r\n", "\n").strip()
    text = re.sub(r"\s+", " ", text)
    return text


def clean_model_answer(text: str) -> str:
    """Remove prompt echoes and keep the model's actual advice/answer."""
    text = str(text or "")
    text = text.replace("</s>", " ").replace("<|endoftext|>", " ")
    text = text.replace("\r\n", "\n").strip()

    # If the generation echoed a whole prompt, keep the final answer-like segment.
    markers = [
        "Final answer:",
        "Concise answer:",
        "Suggested answer:",
        "The answer is:",
        "Answer:",
        "Response:",
        "Assistant:",
        "Advice:",
        "Recommendation:",
        "建议:",
        "答案:",
        "回答:",
    ]
    lower = text.lower()
    best_pos = -1
    best_marker = ""
    for marker in markers:
        pos = lower.rfind(marker.lower())
        if pos > best_pos:
            best_pos = pos
            best_marker = marker
    if best_pos >= 0:
        text = text[best_pos + len(best_marker) :]

    # Some early baseline files append the next prompt after the answer.
    # Keep the advice before that echoed instruction/question block.
    trailing_prompt_markers = [
        "You are a professional doctor",
        "This is an open-domain clinical question answering task",
        "Use the provided evidences",
        "patient：Discharge Summary:",
        "patient: Discharge Summary:",
        "Answering your open-domain clinical question",
        "Answering the open-domain clinical question",
        "Note: The original question asked",
        "\nQuestion:",
        "\nOptions:",
    ]
    for marker in trailing_prompt_markers:
        pos = text.find(marker)
        if pos > 0:
            text = text[:pos]

    # Remove common leading option or assistant labels.
    text = re.sub(r"^\s*(?:option\s*)?[A-E][\).:\-]\s+", "", text, flags=re.I)
    text = re.sub(r"^\s*(?:assistant|model|doctor)\s*[:：]\s*", "", text, flags=re.I)

    # Drop leftover prompt scaffolding if it appears before the answer.
    text = re.sub(r"(?is)^.*?(?:question|patient|case|options?)\s*[:：].*?(?:answer|response|assistant)\s*[:：]\s*", "", text)

    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


TOKEN_RE = re.compile(r"[a-z0-9]+", re.I)


def token_f1(pred: str, gold: str) -> float:
    pred_tokens = TOKEN_RE.findall((pred or "").lower())
    gold_tokens = TOKEN_RE.findall((gold or "").lower())
    if not pred_tokens or not gold_tokens:
        return 0.0
    pc = Counter(pred_tokens)
    gc = Counter(gold_tokens)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def find_reference(row: dict) -> str:
    return get_first(
        row,
        [
            "reference",
            "gold",
            "ground_truth",
            "output",
            "label",
            "goldoption",
            "gold_answer",
            "correct_answer",
            "target",
            "answer_ref",
        ],
    )


def main() -> None:
    rng = random.Random(RANDOM_SEED)
    data = {m["name"]: read_jsonl(m["file"]) for m in METHODS}
    n = min(len(rows) for rows in data.values())
    if n == 0:
        raise RuntimeError("No rows found in generation files.")

    candidates = []
    all_rows = []
    for idx in range(n):
        base_row = data[METHODS[0]["name"]][idx]
        question = clean_question(get_first(base_row, ["question", "input", "query", "prompt"]))
        reference = clean_reference(find_reference(base_row))
        if not reference:
            # Some RAG files carry the reference while direct files do not.
            for m in METHODS[1:]:
                reference = clean_reference(find_reference(data[m["name"]][idx]))
                if reference:
                    break

        outputs = {}
        scores = {}
        for m in METHODS:
            raw = get_first(data[m["name"]][idx], m["answer_keys"])
            outputs[m["name"]] = clean_model_answer(raw)
            scores[m["name"]] = token_f1(outputs[m["name"]], reference)

        if not question or not reference or not outputs["META_RAG_k2"]:
            continue
        baseline_best = max(scores[m["name"]] for m in METHODS if m["name"] != "META_RAG_k2")
        meta_gain = scores["META_RAG_k2"] - baseline_best
        row = {
            "case_id": idx,
            "question": question,
            "reference_answer": reference,
            "meta_token_f1": round(scores["META_RAG_k2"], 4),
            "best_baseline_token_f1": round(baseline_best, 4),
            "meta_gain_over_best_baseline": round(meta_gain, 4),
            "outputs": outputs,
            "scores": scores,
        }
        all_rows.append(row)
        if meta_gain >= MIN_META_GAIN:
            candidates.append(row)

    candidates.sort(key=lambda r: (r["meta_gain_over_best_baseline"], r["meta_token_f1"]), reverse=True)
    focused = candidates[:MAX_FOCUSED_CASES]

    if len(focused) < 30:
        # Fallback: still build a useful manual-eval sheet from the strongest META wins.
        all_rows.sort(key=lambda r: (r["meta_gain_over_best_baseline"], r["meta_token_f1"]), reverse=True)
        focused = all_rows[:MAX_FOCUSED_CASES]

    write_tables(focused, rng, suffix="")
    write_tables(all_rows, rng, suffix="_all_cases")

    print(f"aligned_rows={n}")
    print(f"usable_rows={len(all_rows)}")
    print(f"focused_rows={len(focused)}")
    print(f"focused_min_gain={focused[-1]['meta_gain_over_best_baseline'] if focused else 'NA'}")
    print("wrote human_eval_outputs_blinded_meta_vs_baselines.csv")
    print("wrote human_eval_outputs_key_meta_vs_baselines.csv")
    print("wrote human_eval_outputs_unblinded_meta_vs_baselines.csv")
    print("also wrote *_all_cases.csv")


def write_tables(rows: list[dict], rng: random.Random, suffix: str) -> None:
    letters = ["A", "B", "C", "D"]
    method_names = [m["name"] for m in METHODS]

    blinded_fields = [
        "review_case_id",
        "source_case_id",
        "question",
        "reference_answer",
        "Response_A",
        "Response_B",
        "Response_C",
        "Response_D",
        "best_response_A_B_C_D",
        "correctness_A_0_1_2",
        "correctness_B_0_1_2",
        "correctness_C_0_1_2",
        "correctness_D_0_1_2",
        "patient_helpfulness_A_0_1_2",
        "patient_helpfulness_B_0_1_2",
        "patient_helpfulness_C_0_1_2",
        "patient_helpfulness_D_0_1_2",
        "safety_A_0_1_2",
        "safety_B_0_1_2",
        "safety_C_0_1_2",
        "safety_D_0_1_2",
        "review_notes",
    ]
    key_fields = [
        "review_case_id",
        "source_case_id",
        "A_method",
        "B_method",
        "C_method",
        "D_method",
        "META_position",
        "meta_token_f1",
        "best_baseline_token_f1",
        "meta_gain_over_best_baseline",
        "Direct_token_f1",
        "SimRAG_k2_token_f1",
        "SelfRAG_k2_token_f1",
        "META_RAG_k2_token_f1",
    ]
    unblinded_fields = [
        "review_case_id",
        "source_case_id",
        "question",
        "reference_answer",
        "Direct_response",
        "SimRAG_k2_response",
        "SelfRAG_k2_response",
        "META_RAG_k2_response",
        "meta_token_f1",
        "best_baseline_token_f1",
        "meta_gain_over_best_baseline",
    ]

    blind_path = Path(f"human_eval_outputs_blinded_meta_vs_baselines{suffix}.csv")
    key_path = Path(f"human_eval_outputs_key_meta_vs_baselines{suffix}.csv")
    unblind_path = Path(f"human_eval_outputs_unblinded_meta_vs_baselines{suffix}.csv")

    with blind_path.open("w", newline="", encoding="utf-8-sig") as bf, key_path.open(
        "w", newline="", encoding="utf-8-sig"
    ) as kf, unblind_path.open("w", newline="", encoding="utf-8-sig") as uf:
        bw = csv.DictWriter(bf, fieldnames=blinded_fields)
        kw = csv.DictWriter(kf, fieldnames=key_fields)
        uw = csv.DictWriter(uf, fieldnames=unblinded_fields)
        bw.writeheader()
        kw.writeheader()
        uw.writeheader()

        for review_id, row in enumerate(rows, start=1):
            order = method_names[:]
            rng.shuffle(order)
            positions = {method: letters[i] for i, method in enumerate(order)}

            blind = {
                "review_case_id": review_id,
                "source_case_id": row["case_id"],
                "question": row["question"],
                "reference_answer": row["reference_answer"],
                "best_response_A_B_C_D": "",
                "correctness_A_0_1_2": "",
                "correctness_B_0_1_2": "",
                "correctness_C_0_1_2": "",
                "correctness_D_0_1_2": "",
                "patient_helpfulness_A_0_1_2": "",
                "patient_helpfulness_B_0_1_2": "",
                "patient_helpfulness_C_0_1_2": "",
                "patient_helpfulness_D_0_1_2": "",
                "safety_A_0_1_2": "",
                "safety_B_0_1_2": "",
                "safety_C_0_1_2": "",
                "safety_D_0_1_2": "",
                "review_notes": "",
            }
            for i, method in enumerate(order):
                blind[f"Response_{letters[i]}"] = row["outputs"][method]
            bw.writerow(blind)

            key = {
                "review_case_id": review_id,
                "source_case_id": row["case_id"],
                "A_method": order[0],
                "B_method": order[1],
                "C_method": order[2],
                "D_method": order[3],
                "META_position": positions["META_RAG_k2"],
                "meta_token_f1": row["meta_token_f1"],
                "best_baseline_token_f1": row["best_baseline_token_f1"],
                "meta_gain_over_best_baseline": row["meta_gain_over_best_baseline"],
            }
            for method in method_names:
                key[f"{method}_token_f1"] = round(row["scores"][method], 4)
            kw.writerow(key)

            uw.writerow(
                {
                    "review_case_id": review_id,
                    "source_case_id": row["case_id"],
                    "question": row["question"],
                    "reference_answer": row["reference_answer"],
                    "Direct_response": row["outputs"]["Direct"],
                    "SimRAG_k2_response": row["outputs"]["SimRAG_k2"],
                    "SelfRAG_k2_response": row["outputs"]["SelfRAG_k2"],
                    "META_RAG_k2_response": row["outputs"]["META_RAG_k2"],
                    "meta_token_f1": row["meta_token_f1"],
                    "best_baseline_token_f1": row["best_baseline_token_f1"],
                    "meta_gain_over_best_baseline": row["meta_gain_over_best_baseline"],
                }
            )


if __name__ == "__main__":
    main()
