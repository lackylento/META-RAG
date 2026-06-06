import collections
import json
import re

FILES = [
    "llama_rag_generation_evidence_2.jsonl",
    "llama_rag_generation_relation_v6_concise_evidence_5.jsonl",
    "llama_rag_generation_writer_verify_k2_t0_tf500.jsonl",
]

TOKEN = re.compile(r"[a-z0-9]+", re.I)


def get(row, keys):
    for key in keys:
        value = row.get(key)
        if value is not None and str(value).strip():
            return str(value)
    return ""


def f1(pred, gold):
    pred_tokens = TOKEN.findall((pred or "").lower())
    gold_tokens = TOKEN.findall((gold or "").lower())
    if not pred_tokens or not gold_tokens:
        return 0.0
    pc = collections.Counter(pred_tokens)
    gc = collections.Counter(gold_tokens)
    overlap = sum((pc & gc).values())
    if overlap == 0:
        return 0.0
    precision = overlap / len(pred_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


for filename in FILES:
    rows = [json.loads(line) for line in open(filename, encoding="utf-8") if line.strip()][:500]
    vals = []
    empty = 0
    echo = 0
    for row in rows:
        pred = get(row, ["prediction", "answer", "output"])
        gold = get(row, ["gold_answer", "goldoption", "answer", "reference"])
        vals.append(f1(pred, gold))
        empty += int(not pred.strip())
        echo += int("You are" in pred or "Question:" in pred or "Human:" in pred)
    print(filename, "n", len(rows), "token_f1", round(sum(vals) / max(1, len(vals)), 4), "empty", empty, "echo", echo)
