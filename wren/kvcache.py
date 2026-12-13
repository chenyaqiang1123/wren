# 阶段6b: KV cache 增量解码 —— 生产推理的第二个核心优化
# 问题: generate.py 每生成 1 个 token 就把整条序列重算一遍 → 第 n 步成本 O(n), 总成本 O(n²)
#       生成越长越慢, 而且 99% 的计算在重复算前面 token 的 K/V (它们根本不会变!)
# KV cache 原理: causal attention 里, 位置 t 的 K_t/V_t 只取决于 x_1..x_t —— 一旦算出就永远不变
#       → 把每层的 K,V 存下来; 新 token 只需: ① 算自己的 Q,K,V ② 把 K,V 追加进 cache
#       ③ Q 对全部 cache 做 attention。每步成本 O(1) (与已生成长度无关, 除了 attention 读 cache)
# 两个易错点 (本文件都处理了):
#   ① RoPE 位置: apply_rope 假设从 0 开始; 增量解码时新 token 的绝对位置是 t, 不能每步都从 0 转
#   ② causal mask: 逐 token 解码 (T_new==1) 时 cache 全是"过去", 无需 mask;
#      但 prefill 一次进 T_new>1 个 token 时, 新 token 之间也要下三角 mask ——
#      "cache 全是过去" 只对 T_new==1 成立, 这是 2026-06 审计抓出的 P0
import sys, time, json
import numpy as np
import mlx.core as mx
import mlx.utils as mpu
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

def rope_offset(x, inv_freq, pos0):
    # 与 apply_rope 相同, 但角度用绝对位置 pos0..pos0+T-1 (增量解码的关键)
    T = x.shape[1]
    angles = (mx.arange(T, dtype=mx.float32) + pos0)[:, None] * inv_freq[None, :]
    cos, sin = mx.cos(angles)[None, :, None, :], mx.sin(angles)[None, :, None, :]
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return mx.stack([x1 * cos - x2 * sin, x1 * sin + x2 * cos], axis=-1).reshape(x.shape)

def forward_kv(model, x, pos0, cache):
    """带缓存的前向。x: (B, T_new) token id; cache[i] = (K, V) 各 (B,H,T_cached,D)。原地更新 cache"""
    import math
    x = model.tok_emb(x)   # (B, T, C) —— 增量解码时每步只有 1 个新 token, embedding 查表最便宜
    for i, blk in enumerate(model.blocks):
        h = blk.ln1(x)
        B, T, C = h.shape
        qkv = blk.attn.qkv(h).reshape(B, T, 3, blk.attn.n_head, blk.attn.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]
        q = rope_offset(q, blk.attn.inv_freq, pos0)
        k = rope_offset(k, blk.attn.inv_freq, pos0)
        q, k, v = [mx.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)]  # (B,H,T,D)
        if cache[i] is None:
            cache[i] = (k, v)
        else:
            cache[i] = (mx.concat([cache[i][0], k], axis=2), mx.concat([cache[i][1], v], axis=2))
        K, V = cache[i]
        att = (q @ mx.transpose(K, (0, 1, 3, 2))) / math.sqrt(blk.attn.head_dim)  # (B,H,T,T_kv)
        T_new, T_kv = q.shape[2], K.shape[2]
        if T_new > 1:
            # prefill 一次进 T_new 个 token: 第 k 个新 token 只能看 cache(全过去) + 前 k 个新
            # token → 新增部分要下三角 mask。逐 token 解码 T_new==1 时整段 cache 都是过去,
            # 无需 mask —— 之前这里对 prefill 也省略 mask, 新 token 能看见"未来",
            # prefill 的 logits 全错 (generate_kv 首 token 质量崩坏 / chat 与 eval 不一致)。
            qpos = mx.arange(T_kv - T_new, T_kv)[:, None]   # 新 token 在 T_kv 里的绝对位置
            kpos = mx.arange(T_kv)[None, :]
            att = mx.where(kpos <= qpos, att, mx.finfo(att.dtype).min)
        att = mx.softmax(att, axis=-1)
        y = att @ V
        y = mx.transpose(y, (0, 2, 1, 3)).reshape(B, T, C)
        x = x + blk.attn.proj(y)
        x = x + blk.mlp(blk.ln2(x))
    return model.lm_head(model.ln_f(x))

def generate_kv(model, tok, prompt, max_new=200, temperature=0.8, top_k=40, seed=0,
                progress=None):
    """prefill (整条 prompt 一次算完, 填 cache) → 逐步解码 (每步只喂 1 个 token)"""
    ids = tok.encode(prompt).ids
    out = list(ids)
    key = mx.random.key(seed)
    cache = [None] * len(model.blocks)
    cur = mx.array([ids])                      # (1, T_prompt)
    logits = forward_kv(model, cur, 0, cache)   # prefill: pos0=0
    pos = len(ids)
    t0 = time.time()
    for i in range(max_new):
        last = logits[0, -1] / max(temperature, 1e-6)
        if top_k:
            thr = mx.topk(last, top_k)[0]
            last = mx.where(last < thr, mx.finfo(last.dtype).min, last)
        key, sub = mx.random.split(key)
        nxt = mx.random.categorical(last[None], key=sub)
        if progress and (i + 1) % progress == 0:
            mx.eval(nxt)
            print(f"    {i+1:4d} tokens  {1000*(time.time()-t0)/(i+1):.1f} ms/token", flush=True)
            t0 = time.time()
        cur = mx.array([[int(nxt[0])]])
        out.append(int(cur[0, 0]))   # cur 每步被重置成 1 个 token, 必须自己攒完整序列
        logits = forward_kv(model, cur, pos, cache)
        pos += 1
    mx.eval(logits)
    return tok.decode(out)

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "ckpt_sft"
    n_gen = int(sys.argv[2]) if len(sys.argv) > 2 else 512
    cfg = json.load(open(ckpt + "/config.json"))
    # 之前写死 bpe_16k —— 32k checkpoint 用它 detok 全是乱码。按 vocab 自动选, argv[3] 可覆盖
    tok_file = sys.argv[3] if len(sys.argv) > 3 else (
        "data/bpe_32k.json" if cfg["vocab_size"] > 16384 else "data/bpe_16k.json")
    tok = Tokenizer.from_file(tok_file)
    model = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    model.update(mpu.tree_unflatten(mx.load(ckpt + "/model.safetensors")))
    prompt = "Once upon a time,"

    # ① 无 cache (generate.py 的方式): 每步重算全序列
    from wren.generate import generate
    t0 = time.time(); out_old = generate(model, tok, prompt, max_new=n_gen); t_old = time.time() - t0
    # ② KV cache: prefill 后每步 1 token
    t0 = time.time(); out_new = generate_kv(model, tok, prompt, max_new=n_gen, progress=n_gen // 4); t_new = time.time() - t0

    print(f"\n无 cache : {n_gen} tokens 用时 {t_old:.1f}s = {n_gen/t_old:.0f} tok/s  (越生成越慢, O(n²))")
    print(f"KV cache : {n_gen} tokens 用时 {t_new:.1f}s = {n_gen/t_new:.0f} tok/s  (每步成本恒定)")
    print(f"加速 {t_old/t_new:.1f}x | 输出一致: {out_old.strip() == out_new.strip()}")

if __name__ == "__main__":
    main()
