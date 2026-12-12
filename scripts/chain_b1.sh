#!/bin/bash
# 等 B-fast (硬编码 PID 25864) 结束后自动接棒 B1
cd /Users/jason.chen/.dsh/bot/workspace/llm-training
BF=25864
while kill -0 "$BF" 2>/dev/null; do sleep 60; done
sleep 60
N_LAYER=12 N_EMBD=768 N_HEAD=12 STEPS=287000 BATCH_TOKENS=8192 MICRO_BATCH=2048 LR=2e-3 WARMUP=200 VAL_EVERY=2000 SAVE_EVERY=50000 SEED=1337 nohup .venv/bin/python -u -m wren.train data/train_A.txt data/bpe_16k.json ckpt_expB data/val.txt > train_expB.out 2>&1 &
echo "B1 launched pid=$! $(date)" >> chain_b1.log
