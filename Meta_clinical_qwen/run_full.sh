#!/bin/bash
#SBATCH -J FULLq                             # 作业名为 test
#SBATCH -o FULLq.out                           # stdout 重定向到 test.out
#SBATCH -e FULLq.err                           # stderr 重定向到 test.err
#SBATCH -p compute                            # 作业提交的分区为 compute
#SBATCH -N 1                                  # 作业申请 1 个节点
#SBATCH -t 70:00:00                            # 任务运行的最长时间为 1 小时
#SBATCH --mem 320000
#SBATCH --gres=gpu:a100-sxm4-80gb:2          # 申请 4 卡 A100 80GB

source ~/.bashrc

# 设置运行环境

# python retrieval_front_bm25_mmlu.py
# # 输入要执行的命令，例如 ./hello 或 python test.py 等
python retrieval_layer2_data_count.py
python retrieval_layer3_level.py

python retrieval_layer3_count.py

python retrieval_layer4_H.py

python retrieval_layer5_E.py

python retrieval_layer5_count.py

python retrieval_gen.py

python retrieval_gen_base1_mmlu.py 
python retrieval_gen_base2_evinum_mmlu.py 
python retrieval_rerank_base3.py
python retrieval_gen_base3_evinum.py 
python retrieval_evaluate_qa.py