# 阶段4: 评估。三个层次, 从硬到软:
#   A. 验证集困惑度 (val ppl) — 最客观的语言建模指标, 和训练曲线对照
#   B. 固定提示词续写 — 人工设计的探针: 常识/算术/代码/文学, 看"学会了什么"
#   C. 与基线对比 — 同一个提示词, 不同 checkpoint 放一起看进化
# 原理:
#   - ppl = exp(val_loss), 含义是"模型平均在 vocab_size 的多少分之一里犹豫"。
#     ppl=1 → 完全确定; ppl=vocab → 一无所知(等于随机)
#   - 探针测试的价值不在分数, 在于"哪里先学会、哪里还不会"——指导数据配比
import sys, os, math, json
import mlx.core as mx
import numpy as np
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

def load_model(ckpt_dir, tok_file):
    cfg = json.load(open(os.path.join(ckpt_dir, "config.json")))
    tok = Tokenizer.from_file(tok_file)
    model = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    import mlx.utils as mpu
    flat = mx.load(os.path.join(ckpt_dir, "model.safetensors"))
    model.update(mpu.tree_unflatten(flat))
    return model, tok, cfg

def val_ppl(model, tok, val_file, max_batches=32, block=512):
    with open(val_file) as f:
        text = f.read()
    ids = np.array(tok.encode(text).ids, dtype=np.int32)  # 单文档字符串编码返回单个 Encoding
    arr = mx.array(ids)
    rng_offs = np.random.RandomState(0).randint(0, len(arr) - block - 1, max_batches)
    # 逐块算交叉熵 (和训练一致)
    total, n = 0.0, 0
    for o in rng_offs:
        o = int(o)
        x = mx.array(ids[o:o+block])[None]
        y = mx.array(ids[o+1:o+block+1])[None]
        import mlx.nn as nn
        total += float(nn.losses.cross_entropy(model(x), y, reduction="mean"))
        n += 1
    loss = total / n
    return loss, math.exp(min(loss, 50))

# B 层探针: 每条 prompt 让模型续写, 看行为而非分数
PROBES = [
    ("常识",   "The capital of France is"),
    ("算术",   "12 * 8 ="),
    ("科学",   "Water boils at 100 degrees"),
    ("代码",   "def fibonacci(n):"),
    ("文学",   "It is a truth universally acknowledged,"),
    ("对话",   "Q: What color is the sky?\nA:"),
    ("续写自由", "Once upon a time,"),
]

def safe_encode(tok, text):
    # 小词表可能没见过某些字符 → 编码器抛异常。降级方案: 逐字符查词表, 查不到的跳过
    # (这也是个教学点: 词表太小, 模型连"读题"都读不了)
    try:
        return tok.encode(text).ids
    except Exception:
        vocab = tok.get_vocab()
        ids = []
        for ch in text:
            tid = vocab.get(ch)
            if tid is not None:
                ids.append(tid)
        return ids

def probe(model, tok, prompt, max_new=48, temperature=0.8, top_k=40, seed=0):
    ids = safe_encode(tok, prompt)
    cur = mx.array([ids], dtype=mx.int32)
    key = mx.random.key(seed)
    for _ in range(max_new):
        logits = model(cur)[0, -1]
        if temperature != 1.0:
            logits = logits / temperature
        if top_k:
            kth = mx.partition(-logits, top_k - 1)[top_k - 1]
            logits = mx.where(logits < kth, -float("inf"), logits)
        key, sub = mx.random.split(key)
        nxt = mx.random.categorical(logits[None], key=sub)
        cur = mx.concat([cur, nxt.reshape(1, 1)], axis=1)
    return tok.decode(cur[0].tolist())

def bits_per_byte(ce_nats, tok, val_file):
    """val CE (nats/token) → bits/byte。loss ÷ ln2 = bits/token, 再 ÷ 该词表在真实文本
    上的 tokens/byte。之前 bits/byte 全靠手算 (文档里 0.751/0.753 实际是 nats/byte,
    差 ln2=1.4427 倍), 现在直接算出来, 跨词表比较不再依赖手算常数。"""
    with open(val_file, encoding="utf-8") as f:
        sample = f.read(2_000_000)
    n_tok = len(tok.encode(sample, add_special_tokens=False).ids)
    n_bytes = len(sample.encode("utf-8"))
    return ce_nats / math.log(2) * n_tok / n_bytes

def main():
    ckpt_dir = sys.argv[1]
    tok_file = sys.argv[2]
    val_file = sys.argv[3] if len(sys.argv) > 3 else None
    model, tok, cfg = load_model(ckpt_dir, tok_file)
    n_params = sum(v.size for _, v in __import__("mlx.utils", fromlist=["utils"]).tree_flatten(model.state))
    print(f"模型: {n_params/1e6:.1f}M 参数, vocab={cfg['vocab_size']}\n")

    if val_file and os.path.exists(val_file):
        loss, ppl = val_ppl(model, tok, val_file)
        bpb = bits_per_byte(loss, tok, val_file)
        print(f"[A] 验证集: loss={loss:.3f}  ppl={ppl:.1f}  = {loss*1.4427:.3f} bits/tok = {bpb:.4f} bits/byte\n")

    print("[B] 探针续写 (temperature=0.8, top_k=40):")
    for name, prompt in PROBES:
        out = probe(model, tok, prompt)
        # 只显示 prompt 之后的续写部分
        cont = out[len(prompt):].strip() if out.startswith(prompt) else out.strip()
        print(f"\n--- {name} ---\n{prompt!r}\n  → {cont[:200]!r}")

if __name__ == "__main__":
    main()