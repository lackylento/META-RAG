import json
import re
from typing import List, Dict, Any
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
import torch
from loguru import logger
from tqdm import tqdm
import os
# ------------------------------
# 加载 Tokenizer 与 vLLM LLM
# ------------------------------
def load_tokenizer_and_llm(model_name: str, max_len: int = 4096):
    print("加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True, use_fast=False)
    tokenizer.model_max_length = max_len
    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})
    print(f"Pad Token: {tokenizer.pad_token}, Pad Token ID: {tokenizer.pad_token_id}")
    print(f"Tokenizer 最大长度: {tokenizer.model_max_length}")

    print("加载 vLLM LLM...")
    llm = LLM(model=model_name, max_model_len=tokenizer.model_max_length)
    print("vLLM LLM 加载完成。")
    return tokenizer, llm

# ------------------------------
# 批量扩展性分析函数：判断 Y/N 三要素
# ------------------------------
def batch_extro_analysis(prompts: List[str], llm: LLM) -> List[str]:
    sampling_params = SamplingParams(
        temperature=0.3,
        top_p=0.95,
        top_k=50,
        max_tokens=50
    )
    outputs = llm.generate(prompts, sampling_params)
    results = []
    for out in outputs:
        text = out.outputs[0].text
        answer_part = text.split('Answer:')[-1].strip()
        letters = re.sub(r'[^A-Za-z]', '', answer_part)[:3]
        if len(letters) == 3 and all(c in 'YN' for c in letters):
            results.append(letters)
        else:
            results.append('NNN')
    return results

# ------------------------------
# 主流程：扩展性分析
# ------------------------------
if __name__ == '__main__':
    model_name = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")
    tokenizer, llm = load_tokenizer_and_llm(model_name)

    input_file = 'llama_evidence_heterogeneity_mmlu2.jsonl'
    output_file = 'llama_evidence_extro_mmlu2.jsonl'

    # 加载输入数据
    data_list: List[Dict[str, Any]] = []
    count = 0
    with open(input_file, 'r', encoding='utf-8') as f:
        for line in f:
            data_list.append(json.loads(line))

    # 批量处理每个样本
    with open(output_file, 'w', encoding='utf-8') as f_out:
        for item in tqdm(data_list, desc='Extro Analysis'):
            questions = item.get('retrieved_info', [])
            if not questions:
                continue

            prompts: List[str] = []
            for qi in questions:
                text = qi.get('abstract_text') or qi.get('article_title', '') or ''
                front = (
                    "You are a professional medical expert. Please analyze the following content and answer the following questions: "
                    "1) Does the article's conclusions concentrate on certain ethnic? "
                    "2) Are the experimental results specifically targeted toward a particular regional population? "
                    "3) Are the conditions for these limitations clearly stated?"
                    "please answer the 3 questions with only 3 letters in 'N' for no and 'Y' for yes. The response should start with letters like 'NYY', 'YNY' or other coombinations after the 'Answer:'"
                )
                prompt = (
                    f"{front}\nThe paper abstract:\n{text}\nAnswer:"
                )
                prompts.append(prompt)

            # 批量调用 vLLM 推理
            labels = batch_extro_analysis(prompts, llm)
            # 计算 level_change_score
            scores = [label.count('N') for label in labels]

            # 写回结果
            for qi, lab in zip(questions, labels):
                qi['extro_result'] = lab

            output_data = {
                'question': item.get('question'),
                'options': item.get('options'),
                'answer': item.get('answer'),
                'retrieved_info': questions,
                'level_change': labels,
                'level_change_score': scores
            }
            logger.info(f"Processed sample {count}: extro_result={labels}")
            f_out.write(json.dumps(output_data, ensure_ascii=False) + '\n')
            f_out.flush()
            count += 1
