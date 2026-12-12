#!/bin/bash
# 实验A 数据管线: 清洗新分片 → 全局跨分片去重 → 合并成 train_A.txt
# 设计: N=23.2M 不变, 词表 16k 不变, val.txt 不变 → 只有 D 变化, 缩放曲线干净可比
set -e
cd "$(dirname "$0")"
PY=.venv/bin/python

echo "== 1. 清洗 2016 分片 =="
$PY -m wren.data.clean_data data/shards/ms/shard_2016.parquet data/clean_2016.txt

echo "== 2. 清洗 2022 分片 =="
$PY -m wren.data.clean_data data/shards/ms/shard_2022.parquet data/clean_2022.txt

echo "== 3. 全局去重合并 (train.txt + 2016 + 2022) =="
$PY -m wren.data.merge_dedup data/train_A.txt data/train.txt data/clean_2016.txt data/clean_2022.txt

echo "== 4. 统计 token 数 (用 16k BPE 抽样估算) =="
$PY - <<'EOF'
from tokenizers import Tokenizer
import json
tok = Tokenizer.from_file("data/bpe_16k.json")
# 抽 2000 篇估算平均每篇 token 数, 再乘总篇数
n_docs = sum(1 for _ in open("data/train_A.txt")) // 2  # \n\n\n 分隔 ≈ 每篇后2个空行? 不准, 用字节估算更稳
import os
size = os.path.getsize("data/train_A.txt")
# 用 train.txt 校准: 已知 772,961 篇 = 832M tokens (含val), 平均每篇 ~1077 tokens
# 直接数 train_A 的文档分隔符
count = 0
with open("data/train_A.txt") as f:
    prev_blank = 0
    for line in f:
        if line.strip() == "":
            prev_blank += 1
        else:
            if prev_blank >= 2:
                count += 1
            prev_blank = 0
print(json.dumps({"train_A_docs": count, "size_GB": round(size/1e9, 2),
                  "est_tokens_M": round(count * 1077 / 1e6, 1)}))
EOF
echo "== 完成: data/train_A.txt =="
