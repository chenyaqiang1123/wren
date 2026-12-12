# 阶段6a: 量化 —— 生产部署第一课
# 原理 (仿射量化, 一行公式): 把每组 group_size 个权重共享一个 scale/bias:
#     w ≈ scale · q + bias     (q 是 bits 位整数, 如 4-bit → 16 个离散值)
#   推理时 nn.Linear 自动走 mx.quantized_matmul kernel: 权重以 4-bit 打包成 uint32
#   留在内存里, kernel 在计算时"边解压边算" —— 内存占用 ↓8x, 解码是访存瓶颈 → 速度 ↑
# 对比三样东西: ① 磁盘体积 ② 验证集 loss (质量损失) ③ 生成速度
import os, sys, time, json, math
import numpy as np
import mlx.core as mx
import mlx.nn as nn
import mlx.utils as mpu
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

def masked_ce(model, x, y, m):
    logits = model(x)
    logZ = mx.logsumexp(logits, axis=-1, keepdims=True)
    logp = mx.take_along_axis(logits - logZ, y[..., None], axis=-1)[..., 0]
    return (-logp * m).sum() / mx.maximum(m.sum(), 1.0)

def main():
    ckpt = sys.argv[1] if len(sys.argv) > 1 else "ckpt_sft"
    bits = int(sys.argv[2]) if len(sys.argv) > 2 else 4
    gs = int(sys.argv[3]) if len(sys.argv) > 3 else 64
    cfg = json.load(open(ckpt + "/config.json"))
    tok = Tokenizer.from_file("data/bpe_16k.json")
    flat = mx.load(ckpt + "/model.safetensors")

    def build():
        m = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
        m.update(mpu.tree_unflatten(flat))
        return m

    v_toks = np.load("data/sft_val.npy", mmap_mode="r")
    v_mask = np.load("data/sft_val_mask.npy", mmap_mode="r")
    block = 512; seq_len = block + 1
    cand = np.random.RandomState(0).randint(0, len(v_toks) - seq_len, 64)
    v_offs = [int(o) for o in cand if np.asarray(v_mask[int(o)+1:int(o)+block+1]).sum() > 0][:32]

    def val_loss(model):
        total, nb = 0.0, 0
        for o in v_offs:
            xs = np.stack([v_toks[o:o+block]]); ys = np.stack([v_toks[o+1:o+block+1]])
            ms = np.stack([v_mask[o+1:o+block+1]]).astype(np.float32)
            total += float(masked_ce(model, mx.array(xs), mx.array(ys), mx.array(ms))); nb += 1
        return total / nb

    def gen_speed(model, prompt="The capital of France is", n_gen=200):
        ids = tok.encode(prompt).ids
        cur = mx.array([ids]); key = mx.random.key(0); t0 = time.time()
        for i in range(n_gen):
            logits = model(cur)[0, -1] / 0.8
            thr = mx.topk(logits, 40)[0]
            logits = mx.where(logits < thr, mx.finfo(logits.dtype).min, logits)
            key, sub = mx.random.split(key)
            cur = mx.concat([cur, mx.random.categorical(logits[None], key=sub).reshape(1,1)], axis=1)
        mx.eval(cur)
        dt = time.time() - t0
        return n_gen / dt, tok.decode(cur[0].tolist())

    model = build()
    vl = val_loss(model); sp, out = gen_speed(model)
    n = sum(p.size for _, p in mpu.tree_flatten(model.state))
    print(f"[fp32 基线]   验证loss={vl:.4f}  生成={sp:.0f} tok/s  权重内存≈{n*4/1e6:.0f}MB", flush=True)

    # 量化: nn.quantize 递归把所有带 to_quantized 的模块 (nn.Linear) 换成 QuantizedLinear
    t0 = time.time()
    nn.quantize(model, group_size=gs, bits=bits)
    mx.eval(model.state)
    vl_q = val_loss(model); sp_q, out_q = gen_speed(model)
    qflat = dict(mpu.tree_flatten(model.state))
    outdir = f"{ckpt}_q{bits}"
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, "model.safetensors")
    mx.save_safetensors(path, qflat)
    json.dump({**cfg, "quantized": True, "bits": bits, "group_size": gs},
              open(os.path.join(outdir, "config.json"), "w"))
    sz = os.path.getsize(path)
    n_q = sum(p.size if hasattr(p, 'size') else p.nbytes for _, p in mpu.tree_flatten(model.state))
    print(f"[{bits}-bit g={gs}] 验证loss={vl_q:.4f}  生成={sp_q:.0f} tok/s  "
          f"文件={sz/1e6:.0f}MB (vs fp32 {os.path.getsize(ckpt+'/model.safetensors')/1e6:.0f}MB)  用时{time.time()-t0:.0f}s", flush=True)
    print("\n--- 生成对比 (同 prompt, 同 seed) ---")
    print("fp32 :", out[:200])
    print(f"{bits}bit:", out_q[:200])

if __name__ == "__main__":
    main()
