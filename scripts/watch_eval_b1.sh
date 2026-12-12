#!/bin/bash
# B1 结束后自动跑定偏移评估, 结果落盘 eval_B1.out
cd /Users/jason.chen/.dsh/bot/workspace/llm-training
while kill -0 41982 2>/dev/null; do sleep 120; done
sleep 120   # 等权重文件落盘稳定
tail -2 train_expB.out >> chain_b1.log   # 留痕: B1 最后几行
.venv/bin/python -m wren.eval ckpt_expB data/bpe_16k.json data/val.txt > eval_B1.out 2>&1
echo "B1 eval done $(date)" >> chain_b1.log
