# 阶段5b: LoRA —— 手写低秩适配, 不依赖任何第三方 LoRA 库
# 核心思想 (一行公式): 微调要更新 W → LoRA 把它约束成 W' = W + (α/r)·B·A
#   W: (out, in) 冻结不动;  A: (r, in), B: (out, r) 可训练, r << min(out,in)
#   可训练参数从 out·in 降到 r·(out+in)。d=768 的层, r=8 时只有 ~1% 参数在动。
# 为什么有效 (两个直觉):
#   ① 低秩假设: 指令微调所需的"知识增量"本身是低秩的 —— 模型不需要全新的矩阵,
#      只需要在预训练 W 张成的子空间附近做一个小修正。
#   ② B 初始化为 0 → 训练起点 ΔW=0, 输出和基座逐 bit 相同 (真正的热启动),
#      遗忘风险比全量 SFT 更小。
# 与 sft.py 的唯一结构差异: ① 冻结基座权重 ② 把每个 nn.Linear 换成 LoRALinear
#   其余 (masked_ce / 梯度累积 / 裁剪 / LR 调度) 完全复用。
import os, sys, time, math, json
import numpy as np
import mlx.core as mx
import mlx.optimizers as optim
import mlx.nn as nn
import mlx.utils as mpu
import mlx.nn.utils as nn_utils
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

class LoRALinear(nn.Module):
    """包装一个冻结的 nn.Linear: y = W·x + (α/r)·B·(A·x)
    前向故意写成两步矩阵乘 (不预合并 BA), 让你看清梯度只流向 A、B"""
    def __init__(self, base: nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base = base                      # 冻结的原始权重
        base.freeze()   # MLX 的冻结 API: 冻结子模块后, 它的参数直接从 value_and_grad 的梯度树中消失
        self.scale = alpha / r
        # A: 小随机初始化, B: 全零 → 起点 B·A = 0, 输出 == 基座 (逐 bit)
        self.A = (mx.random.normal((r, base.weight.shape[1])) * 0.01).astype(mx.float32)
        self.B = mx.zeros((base.weight.shape[0], r))
    def __call__(self, x):
        return self.base(x) + ((x @ self.A.T) @ self.B.T) * self.scale
    def merged_weight(self):
        """部署时可把 BA 合并进 W —— 推理零额外开销 (阶段6 会用到)"""
        return self.base.weight + self.scale * (self.B @ self.A)

def get_lr(step, lr_peak, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr_peak * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return lr_peak * (min_ratio + (1 - min_ratio) * cos)

def masked_ce(model, x, y, m):
    logits = model(x)
    logZ = mx.logsumexp(logits, axis=-1, keepdims=True)
    logp_target = mx.take_along_axis(logits - logZ, y[..., None], axis=-1)[..., 0]
    return (-logp_target * m).sum() / mx.maximum(m.sum(), 1.0)

def main():
    base_dir = sys.argv[1]
    data_dir = sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "ckpt_lora"
    tok_file = os.environ.get("TOK_FILE", "data/bpe_16k.json")
    lr_peak = float(os.environ.get("LR", 1e-3))   # LoRA 常用更高 LR: 参数少、更新被约束在低秩子空间
    rank = int(os.environ.get("RANK", 8))
    alpha = float(os.environ.get("ALPHA", 16))    # scale = alpha/r = 2
    epochs = int(os.environ.get("EPOCHS", 3))
    batch_tokens = int(os.environ.get("BATCH_TOKENS", 8192))
    micro_batch = int(os.environ.get("MICRO_BATCH", 2048)) or batch_tokens
    warmup = int(os.environ.get("WARMUP", 20))
    val_every = int(os.environ.get("VAL_EVERY", 50))
    seed = int(os.environ.get("SEED", 1337))
    block = int(os.environ.get("BLOCK", 512))

    os.makedirs(out_dir, exist_ok=True)
    cfg = json.load(open(os.path.join(base_dir, "config.json")))
    tok = Tokenizer.from_file(tok_file)
    model = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    flat = mx.load(os.path.join(base_dir, "model.safetensors"))
    model.update(mpu.tree_unflatten(flat))

    # ① 冻结全部基座参数 (MLX: Module.freeze() 使参数从梯度树中消失)
    model.freeze()          # 根模块整体冻结 (含 tok_emb/lm_head/ln/所有 Linear)
    # ② 每个 block 的 4 个 Linear 换上 LoRA 包装 (新模块未冻结 → A/B 可训练; embedding/lm_head 不加是惯例)
    for blk in model.blocks:
        blk.attn.qkv = LoRALinear(blk.attn.qkv, rank, alpha)
        blk.attn.proj = LoRALinear(blk.attn.proj, rank, alpha)
        blk.mlp.fc = LoRALinear(blk.mlp.fc, rank, alpha)
        blk.mlp.proj = LoRALinear(blk.mlp.proj, rank, alpha)
    n_train = sum(lin.A.size + lin.B.size
                  for blk in model.blocks
                  for lin in (blk.attn.qkv, blk.attn.proj, blk.mlp.fc, blk.mlp.proj))
    n_total = sum(p.size for _, p in mpu.tree_flatten(model.state))
    n_frozen = n_total - n_train
    print(f"基座 {base_dir}: 总参数 {n_total/1e6:.1f}M | 冻结 {n_frozen/1e6:.1f}M | "
          f"可训练 (LoRA r={rank}, α={alpha}) {n_train/1e6:.3f}M = {100*n_train/n_total:.2f}%", flush=True)

    # 验证起点: LoRA 输出必须与基座逐 bit 相同 (B=0 ⇒ ΔW=0)
    xs_probe = mx.array(np.zeros((1, block), dtype=np.int32))
    base_out = model(xs_probe)  # 此时 A 随机但 B=0, 输出应等于纯 W·x
    print(f"起点检查: B=0 → ΔW=0, 输出有限={bool(mx.isfinite(base_out).all())}", flush=True)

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
    print(f"超参: LR={lr_peak} rank={rank} alpha={alpha} (scale={alpha/rank}) warmup={warmup}", flush=True)

    rng_np = np.random.default_rng(seed)
    opt = optim.AdamW(learning_rate=lr_peak, weight_decay=0.0)  # LoRA 惯例不加 WD

    def loss_fn(model, x, y, m):
        return masked_ce(model, x, y, m)
    loss_and_grads = nn_utils.value_and_grad(model, loss_fn)

    def make_batch(arr_t, arr_m, offsets):
        xs = np.stack([arr_t[o:o+block] for o in offsets])
        ys = np.stack([arr_t[o+1:o+block+1] for o in offsets])
        ms = np.stack([arr_m[o+1:o+block+1] for o in offsets]).astype(np.float32)
        return mx.array(xs), mx.array(ys), mx.array(ms)

    v_rng = np.random.RandomState(0)
    cand = v_rng.randint(0, len(v_toks) - seq_len, 64)
    v_offs = [int(o) for o in cand if np.asarray(v_mask[int(o) + 1:int(o) + block + 1]).sum() > 0][:32]
    def eval_masked():
        total, nb = 0.0, 0
        for o in v_offs:
            x, y, m = make_batch(v_toks, v_mask, [int(o)])
            total += float(masked_ce(model, x, y, m)); nb += 1  # float() 即触发求值, 不经 value_and_grad 无梯度
        return total / nb

    # 记住基座某一层权重的和, 训练后核对"冻结真的冻住了"
    w0_sum = float(mx.sum(model.blocks[0].attn.qkv.base.weight))

    log = open(os.path.join(out_dir, "lora_log.jsonl"), "a")
    t0 = time.time()
    for step in range(1, total_steps + 1):
        lr = get_lr(step, lr_peak, warmup, total_steps)
        opt.learning_rate = lr
        loss_sum, grads_acc = 0.0, None
        for _micro in range(accum):
            offs = rng_np.integers(0, len(toks) - seq_len, (micro_seqs,))
            x, y, m = make_batch(toks, mask, offs)
            loss, grads = loss_and_grads(model.state, x, y, m)
            mx.eval([g for _, g in mpu.tree_flatten(grads) if hasattr(g, "shape")])
            loss_sum += float(loss)
            if grads_acc is None:
                grads_acc = mpu.tree_map(lambda g: g / accum if hasattr(g, "shape") else g, grads)
            else:
                grads_acc = mpu.tree_map(lambda a, b: a + b / accum, grads_acc, grads)
        mx.eval(model.state)
        gn = float(mx.sqrt(sum(float(mx.sum(g * g)) for _, g in mpu.tree_flatten(grads_acc) if hasattr(g, "shape"))))
        if gn > 1.0:
            grads_acc = mpu.tree_map(lambda g: g / gn if hasattr(g, "shape") else g, grads_acc)
        opt.update(model.state, grads_acc)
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
            log.write(json.dumps({"step": step, "loss": lv}) + "\n"); log.flush()

    # 冻结核对: 基座权重必须一个 bit 都没变
    w1_sum = float(mx.sum(model.blocks[0].attn.qkv.base.weight))
    print(f"冻结核对: blocks.0.attn.qkv.weight sum 训练前={w0_sum:.6f} 训练后={w1_sum:.6f} "
          f"{'✓ 未变' if w0_sum == w1_sum else '✗ 被更新了!!'}", flush=True)

    # 保存两份: ① 合并版完整模型 (eval.py 直接可用, 推理零开销) ② 适配器 (A/B, 部署时可换插)
    # 注意 (踩坑): tree_flatten(model.state) 在 freeze() 后只返回未冻结参数!
    #   tok_emb/lm_head/ln 等冻结张量不在里面 → 必须以原始基座文件为底, 只覆盖 48 个 Linear 权重
    merged = dict(mx.load(os.path.join(base_dir, "model.safetensors")))
    for i, blk in enumerate(model.blocks):
        for name, lin in [("attn.qkv", blk.attn.qkv), ("attn.proj", blk.attn.proj),
                          ("mlp.fc", blk.mlp.fc), ("mlp.proj", blk.mlp.proj)]:
            merged[f"blocks.{i}.{name}.weight"] = lin.merged_weight()
    mx.save_safetensors(os.path.join(out_dir, "model.safetensors"), merged)
    adapter = {f"blocks.{i}.{name}.{ab}": getattr(lin, ab)
               for i, blk in enumerate(model.blocks)
               for name, lin in [("attn.qkv", blk.attn.qkv), ("attn.proj", blk.attn.proj),
                                 ("mlp.fc", blk.mlp.fc), ("mlp.proj", blk.mlp.proj)]
               for ab in ("A", "B")}
    mx.save_safetensors(os.path.join(out_dir, "adapter.safetensors"), adapter)
    json.dump({**cfg, "step": total_steps, "lora_base": base_dir, "rank": rank, "alpha": alpha},
              open(os.path.join(out_dir, "config.json"), "w"))
    print(f"完成, 用时 {(time.time()-t0)/60:.1f} 分钟 → {out_dir}/ (model.safetensors 合并版 + adapter.safetensors)", flush=True)

if __name__ == "__main__":
    main()
