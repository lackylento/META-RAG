import json
import re
from typing import List
from transformers import AutoTokenizer, AutoModelForCausalLM, GenerationConfig
from vllm import LLM, SamplingParams
import torch
import os

# ============================================================
#  读取 JSONL（重头修复部分）
# ============================================================
def load_jsonl(path: str):
    """逐行安全读取 JSONL 文件"""
    data = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                data.append(json.loads(line))
            except json.JSONDecodeError as e:
                print(f"[JSONL 解析错误] {e} | 内容片段: {line[:80]}")
    return data


# ============================================================
#  加载 HuggingFace Tokenizer + PyTorch Model
# ============================================================
def load_model_and_tokenizer(model_name: str):
    print("加载 Tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=False, trust_remote_code=True)
    tokenizer.model_max_length = 4096

    if tokenizer.pad_token is None:
        tokenizer.add_special_tokens({'pad_token': tokenizer.eos_token})

    print(f"Pad Token: {tokenizer.pad_token}, Pad Token ID: {tokenizer.pad_token_id}")

    print("加载 Transformer 模型（用于 prompt 格式一致性）...")
    model = AutoModelForCausalLM.from_pretrained(model_name, trust_remote_code=True)
    model.config.max_position_embeddings = tokenizer.model_max_length

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device)
    model.generation_config = GenerationConfig.from_pretrained(model_name)

    return tokenizer, model


# ============================================================
#  创建 vLLM 推理引擎
# ============================================================
def create_vllm(llm_model_name: str, tokenizer):
    llm = LLM(
        model=llm_model_name,
        max_model_len=tokenizer.model_max_length
    )
    print("vLLM 模型加载完成")
    return llm


# ============================================================
#  主处理流程
# ============================================================
def process_json_file(input_file: str, output_file: str, tokenizer, llm):

    # ----------- 读取 JSONL 文件 -----------
    data_list = load_jsonl(input_file)
    print(f"总共读取到 {len(data_list)} 条数据。")

    sampling_params = SamplingParams(
        temperature=0.8,
        top_p=0.95,
        top_k=50,
        max_tokens=50
    )

    count = 0

    with open(output_file, "w", encoding="utf-8") as f_out:
        for data in data_list:

            if count > 5000:
                break

            if not isinstance(data, dict):
                print(f"[警告] 第 {count} 条不是 dict，跳过")
                count += 1
                continue

            question_items = data.get("retrieved_info", [])

            # ========== 构建提示词 ==========
            front = (
                "You are a professional medical expert. Please analyze the following content "
                "to determine whether the data was randomly selected, whether the data is complete, "
                "whether the conclusions are unbiased, and whether the blind selection method was used."
            )
            prompt = (
                "Please analyze the content based on the four aspects mentioned earlier, "
                "and output the result only in 4 letters, as a string of Y and N "
                "to indicate yes or no, like:"
            )
            example = (
                "(Y/N)(Y/N)(Y/N)(Y/N)\n"
                "Randomly selected: yes/no\n"
                "Data complete: yes/no\n"
                "Conclusions unbiased: yes/no\n"
                "Suitable blind selection method: yes/no\n"
            )

            prompts: List[str] = []

            # 构建 vLLM 批处理输入
            for info in question_items:
                text = info.get("abstract_text") or info.get("article_title", "")

                full_prompt = (
                    f"{front}\nThe paper abstract:\n{text}\n\n"
                    f"{prompt}\n{example}\nAnswer:"
                )
                prompts.append(full_prompt)

            # ========== 批量推理 ==========
            outputs = llm.generate(prompts, sampling_params)

            level_change = []
            level_change_score = []

            # ========== 解析模型输出 ==========
            for out in outputs:
                model_output = out.outputs[0].text

                # 提取 Answer: 后的文本
                answer_part = model_output.split("Answer:")[-1].strip()

                # 只保留 Y/N
                letters = re.sub(r"[^YNyn]", "", answer_part).upper()[:4]

                if len(letters) == 4 and all(c in "YN" for c in letters):
                    level_change.append(letters)
                    level_change_score.append(letters.count("N"))
                else:
                    level_change.append("NNNN")
                    level_change_score.append(4)

            # ========== 写入 JSONL ==========
            output_data = {
                "question": data.get("question"),
                "options": data.get("options"),
                "answer": data.get("answer"),
                "retrieved_info": question_items,
                "level_change": level_change,
                "level_change_score": level_change_score
            }

            f_out.write(json.dumps(output_data, ensure_ascii=False) + "\n")
            f_out.flush()

            print(f"[OK] Processed {count}: {level_change}")

            count += 1


# ============================================================
#  入口
# ============================================================
if __name__ == "__main__":
    model_name = os.environ.get("MODEL_NAME", "/home/mzsun/pico/qwen7")

    tokenizer, transformer_model = load_model_and_tokenizer(model_name)
    llm = create_vllm(model_name, tokenizer)

    input_file = "llama_evidence_processed_final3.jsonl"
    output_file = "llama_evidence_processed_level_mmlu2.jsonl"

    process_json_file(input_file, output_file, tokenizer, llm)
