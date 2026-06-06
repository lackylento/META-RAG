import json
import random
from typing import List, Dict

# 配置部分
INPUT_JSONL_PATH = 'llama_evidence_processed_final3.jsonl'  # 输入的JSONL文件路径
OUTPUT_JSONL_PATH = 'llama_evidence_En_processed_mmlu_base3.jsonl'  # 输出的JSONL文件路径

RANDOM_SEED = 50
random.seed(RANDOM_SEED)

def read_jsonl(file_path: str) -> List[Dict]:
    """读取JSONL文件并返回列表字典"""
    data = []
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data

def write_jsonl(data: List[Dict], file_path: str):
    """将列表字典写入JSONL文件"""
    with open(file_path, 'w', encoding='utf-8') as f:
        for entry in data:
            f.write(json.dumps(entry, ensure_ascii=False) + '\n')

def process_data(data: List[Dict]) -> List[Dict]:
    """处理所有数据条目，随机打乱支持证据顺序"""
    for entry in data:
        retrieved_info = entry.get('retrieved_info', [])
        if not retrieved_info:
            continue  # 如果没有支持证据，跳过

        # 随机打乱证据顺序以减轻位置偏差
        random.shuffle(retrieved_info)
        entry['retrieved_info'] = retrieved_info
        print(f"已随机打乱证据顺序。")
    
    return data

def main():
    # 读取数据
    data = read_jsonl(INPUT_JSONL_PATH)
    print(f"读取到 {len(data)} 条数据。")

    # 处理数据
    processed_data = process_data(data)

    # 写入结果
    write_jsonl(processed_data, OUTPUT_JSONL_PATH)
    print(f"处理完成，结果已保存到 {OUTPUT_JSONL_PATH}。")

if __name__ == "__main__":
    main()
