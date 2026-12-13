# 阶段5: SFT —— 与 train.py 的三处本质区别 (其余完全一致):
#   ① 热启动: 从预训练权重 (ckpt_expB) 出发, 不是随机初始化
#   ② loss masking: 逐位置 CE × mask, 只对 response 算 loss (prompt 是条件不是目标)
#   ③ 超参: LR 低一个量级 (2e-4 vs 2e-3), weight_decay=0
#      —— LR 太高会灾难性遗忘 (冲毁预训练特征); WD 把权重往 0 拉, 与热启动对抗
# 原理: SFT 没有新数学 —— 还是 next-token CE, 只是"哪些位置算 loss"由数据决定。
#      预训练: mask 全 1。SFT: mask 由 prepare_sft_data.py 生成 (0=prompt, 1=response)。
import os, sys, time, math, json
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
import mlx.nn as nn
import mlx.utils as mpu
import mlx.nn.utils as nn_utils
from wren.minigpt import MiniGPT
from wren.train import drop_frozen   # 冻结 RoPE inv_freq, 与预训练同一处修 (见 wren/train.py)
from tokenizers import Tokenizer

def get_lr(step, lr_peak, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr_peak * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return lr_peak * (min_ratio + (1 - min_ratio) * cos)

def masked_ce(model, x, y, m):
    """逐位置交叉熵 × mask。m: (B,T) float, 1=监督位置(response), 0=屏蔽(prompt)。
    显式写出 log-softmax, 让你看清 masking 到底乘在哪里:
      CE_i = -log softmax(logits_i)[y_i],  loss = Σ CE_i·m_i / Σ m_i"""
    logits = model(x)                                  # (B,T,V)
    logZ = mx.logsumexp(logits, axis=-1, keepdims=True) # 配分函数 (数值稳定版)
    logp_target = mx.take_along_axis(logits - logZ, y[..., None], axis=-1)[..., 0]  # (B,T)
    # 分母保护: 整窗落在 prompt 区时 m.sum()=0, 0/0=nan 会污染梯度→权重。
    # (Dolly 有超长 context, 512 窗可能整窗都在 prompt 里 —— 实测 16 个验证窗中就有 2 个)
    return (-logp_target * m).sum() / mx.maximum(m.sum(), 1.0)

def main():
    base_dir = sys.argv[1]      # 热启动的预训练 ckpt 目录 (含 model.safetensors + config.json)
    data_dir = sys.argv[2]      # sft_train.npy / sft_train_mask.npy / sft_val*.npy 所在目录
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "ckpt_sft"
    tok_file = os.environ.get("TOK_FILE", "data/bpe_16k.json")
    lr_peak = float(os.environ.get("LR", 2e-4))
    epochs = int(os.environ.get("EPOCHS", 3))
    batch_tokens = int(os.environ.get("BATCH_TOKENS", 8192))
    micro_batch = int(os.environ.get("MICRO_BATCH", 2048)) or batch_tokens
    warmup = int(os.environ.get("WARMUP", 20))
    val_every = int(os.environ.get("VAL_EVERY", 50))
    weight_decay = float(os.environ.get("WEIGHT_DECAY", 0.0))  # SFT 默认 0: WD 与热启动对抗
    seed = int(os.environ.get("SEED", 1337))
    block = int(os.environ.get("BLOCK", 512))

    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(base_dir, "config.json")))
    tok = Tokenizer.from_file(tok_file)
    model = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    flat = mx.load(os.path.join(base_dir, "model.safetensors"))
    model.update(mpu.tree_unflatten(flat))   # ① 热启动: 预训练权重灌进来
    n_params = sum(v.size for _, v in mpu.tree_flatten(model.state))
    print(f"热启动 {base_dir}: {n_params/1e6:.1f}M 参数 (L={cfg['n_layer']} d={cfg['n_embd']} H={cfg['n_head']})", flush=True)

    # 数据: memmap 读 npy (与预训练同样的流式思路, 虽然这里只有几 MB)
    toks = np.load(f"{data_dir}/sft_train.npy", mmap_mode="r")
    mask = np.load(f"{data_dir}/sft_train_mask.npy", mmap_mode="r")
    v_toks = np.load(f"{data_dir}/sft_val.npy", mmap_mode="r")
    v_mask = np.load(f"{data_dir}/sft_val_mask.npy", mmap_mode="r")
    seq_len = block + 1
    batch_seqs = max(1, batch_tokens // seq_len)
    micro_seqs = max(1, micro_batch // seq_len)
    accum = max(1, batch_tokens // micro_batch)
    steps_per_epoch = len(toks) // batch_tokens
    total_steps = steps_per_epoch * epochs
    print(f"数据: {len(toks)/1e6:.2f}M tokens, {steps_per_epoch} 步/epoch × {epochs} = {total_steps} 步", flush=True)
    print(f"超参: LR={lr_peak} WD={weight_decay} warmup={warmup} micro_batch={micro_batch}×{accum}", flush=True)

    rng_np = np.random.default_rng(seed)
    opt = optim.AdamW(learning_rate=lr_peak, weight_decay=weight_decay)

    # 与 train.py 完全相同的包装模式 (已实测验证): value_and_grad(model, fn) 返回的
    # 函数接收 (model.state, *args); MLX 的 Module.state 属性返回模块自身(可调用),
    # inner_fn 会先 model.update(tracers) 再调 fn → fn 第一个参数拿到带 tracers 的模块
    def loss_fn(model, x, y, m):
        return masked_ce(model, x, y, m)
    loss_and_grads = nn_utils.value_and_grad(model, loss_fn)

    def make_batch(arr_t, arr_m, offsets):
        xs = np.stack([arr_t[o:o+block] for o in offsets])
        ys = np.stack([arr_t[o+1:o+block+1] for o in offsets])
        ms = np.stack([arr_m[o+1:o+block+1] for o in offsets]).astype(np.float32)  # ② mask 对齐到 y
        return mx.array(xs), mx.array(ys), mx.array(ms)

    # 验证: 固定偏移 (RandomState(0), 与 eval.py 同一把尺子) → 曲线无采样抖动
    v_rng = np.random.RandomState(0)
    cand = v_rng.randint(0, len(v_toks) - seq_len, 64)
    # 只保留有监督位置的窗口 (全零 mask 窗口 loss 无定义, 剔除不参与平均)
    v_offs = [int(o) for o in cand if np.asarray(v_mask[int(o) + 1:int(o) + block + 1]).sum() > 0][:32]
    def eval_masked():
        total, nb = 0.0, 0
        for o in v_offs:
            x, y, m = make_batch(v_toks, v_mask, [int(o)])
            total += float(masked_ce(model, x, y, m)); nb += 1
        return total / nb

    log = open(os.path.join(out_dir, "sft_log.jsonl"), "a")
    t0 = time.time()
    for step in range(1, total_steps + 1):
        lr = get_lr(step, lr_peak, warmup, total_steps)
        opt.learning_rate = lr
        loss_sum, grads_acc = 0.0, None
        for _micro in range(accum):
            offs = rng_np.integers(0, len(toks) - seq_len, (micro_seqs,))
            x, y, m = make_batch(toks, mask, offs)
            loss, grads = loss_and_grads(model.state, x, y, m)
            mx.eval([g for _, g in mpu.tree_flatten(grads)])
            loss_sum += float(loss)
            if grads_acc is None:
                grads_acc = mpu.tree_map(lambda g: g / accum if hasattr(g, "shape") else g, grads)
            else:
                grads_acc = mpu.tree_map(lambda a, b: a + b / accum, grads_acc, grads)
        mx.eval(model.state)
        # 梯度裁剪 (与预训练一致: 全局 L2 > 1 时缩放)
        gn = float(mx.sqrt(sum(float(mx.sum(g * g)) for _, g in mpu.tree_flatten(grads_acc))))
        if gn > 1.0:
            grads_acc = mpu.tree_map(lambda g: g / gn if hasattr(g, "shape") else g, grads_acc)
        opt.update(model.state, drop_frozen(grads_acc))   # 冻结 RoPE inv_freq

        mx.eval(model.state)
        if step % 10 == 0 or step == 1:
            elapsed = time.time() - t0
            lv = loss_sum / accum
            extra = ""
            if step % val_every == 0 or step == 1:
                vl = eval_masked()
                extra = f"  val={vl:.3f}"
                print(f"[val] step {step}  val_loss={vl:.4f}  val_ppl={math.exp(min(vl,50)):.1f}", flush=True)
            print(f"step {step:5d}/{total_steps}  loss={lv:.3f}{extra}  lr={lr:.2e}  "
                  f"{step*batch_tokens/max(elapsed,1e-9):.0f} tok/s  {elapsed/60:.1f}min", flush=True)
            log.write(json.dumps({"step": step, "loss": lv, "val": None, "lr": lr}) + "\n"); log.flush()

    mx.save_safetensors(os.path.join(out_dir, "model.safetensors"), dict(mpu.tree_flatten(model.state)))
    json.dump({**cfg, "step": total_steps, "sft_base": base_dir}, open(os.path.join(out_dir, "config.json"), "w"))
    print(f"完成, 用时 {(time.time()-t0)/60:.1f} 分钟 → {out_dir}/model.safetensors", flush=True)

if __name__ == "__main__":
    main()
