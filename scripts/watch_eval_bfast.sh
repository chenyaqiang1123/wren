#!/bin/bash
# B-fast 结束后自动跑定偏移评估, 结果落盘 eval_Bfast.out
cd /Users/jason.chen/.dsh/bot/workspace/llm-training
while kill -0 25864 2>/dev/null; do sleep 60; done
sleep 180   # 等链式脚本把 B1 拉起来后再评估, 避免同时抢 GPU 太狠
.venv/bin/python -m wren.eval ckpt_expBfast data/bpe_16k.json data/val.txt > eval_Bfast.out 2>&1
echo "eval done $(date)" >> chain_b1.log
