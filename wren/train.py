# 阶段1: 训练循环
# 一次训练步的完整闭环: 取batch → 前向算loss → 反向算梯度 → clip → 优化器更新 → 清零
# 超参的直觉:
#   lr(学习率): 每步迈多大。太大震荡发散, 太小学得慢。小模型常用 1e-3~3e-4
#   warmup: 开头几百步 lr 从 0 爬升, 防止初始梯度大时一步迈坏
#   cosine decay: lr 之后按余弦曲线降到接近 0, 后期精修
#   weight_decay: 惩罚大权重=正则化, 防过拟合 (AdamW 的 W 就是这个意思)
#   batch: 一次平均多少数据的梯度。越大越稳但越慢; 显存不够用"梯度累积"模拟大 batch
import os, sys, time, math, json
import mlx.core as mx
import mlx.optimizers as optim
import mlx.nn as nn
import mlx.utils as mpu
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

def drop_frozen(grads):
    """把名字为 inv_freq 的叶子从梯度树里剔掉 (递归进嵌套 dict)。
    inv_freq 是 RoPE 的频率常数 10000^(-2i/d), 但它是普通属性 → tree_flatten 把它当
    可训练叶子 → AdamW 对它的 weight_decay 会把它往 0 压 (实测 ckpt_sft32k 里从 1.0
    被压到 0.498, 等于全模型 RoPE 频率整体 ×2, 位置编码悄悄坏掉)。
    MLX 行为 (已实测): apply_gradients 容忍比 model.state 少的 key, 缺的叶子不动;
    model.update 传子树也合法。所以只在 update 前过滤, 不动模型定义,
    checkpoint 结构不变 (inv_freq 仍在树里, 只是永远拿到零梯度)。"""
    if isinstance(grads, dict):
        return {k: drop_frozen(v) for k, v in grads.items() if k != "inv_freq"}
    if isinstance(grads, list):   # ModuleList 在树里是 list —— 第一版只处理 dict, inv_freq 漏网
        return [drop_frozen(v) for v in grads]
    return grads

def get_lr(step, lr_peak, warmup, total, min_ratio=0.1):
    if step < warmup:
        return lr_peak * step / max(1, warmup)
    prog = (step - warmup) / max(1, total - warmup)
    cos = 0.5 * (1 + math.cos(math.pi * min(1.0, prog)))
    return lr_peak * (min_ratio + (1 - min_ratio) * cos)

def main():
    data_file = sys.argv[1]
    tok_file = sys.argv[2]
    out_dir = sys.argv[3] if len(sys.argv) > 3 else "ckpt"
    val_file = sys.argv[4] if len(sys.argv) > 4 else None  # 验证集: 没见过的数据, 衡量真学习vs背书写
    n_layer = int(os.environ.get("N_LAYER", 6))
    n_embd = int(os.environ.get("N_EMBD", 384))
    n_head = int(os.environ.get("N_HEAD", 6))
    block_size = int(os.environ.get("BLOCK", 512))
    batch_tokens = int(os.environ.get("BATCH_TOKENS", 8192))
    lr_peak = float(os.environ.get("LR", 2e-3))
    total_steps = int(os.environ.get("STEPS", 2000))
    warmup = int(os.environ.get("WARMUP", 100))
    val_every = int(os.environ.get("VAL_EVERY", 500))
    save_every = int(os.environ.get("SAVE_EVERY", 0))  # >0 时每 save_every 步存一次中间 ckpt (长训练防崩)
    weight_decay = 0.1
    seed = int(os.environ.get("SEED", 1337))
    # 架构开关 (默认关 → 老 ckpt/老 config 完全兼容; 新 ckpt 写进 config.json, loader 用 from_cfg 重建)
    qknorm = bool(int(os.environ.get("QKNORM", 0)))
    swiglu = bool(int(os.environ.get("SWIGLU", 0)))
    tied = bool(int(os.environ.get("TIED", 0)))
    arch_flags = {k: v for k, v in (("qknorm", qknorm), ("swiglu", swiglu), ("tied", tied)) if v}

    os.makedirs(out_dir, exist_ok=True)
    tok = Tokenizer.from_file(tok_file)
    vocab = tok.get_vocab_size()
    import numpy as np
    # 流式编码落盘 (数据缩放实验的关键工程改动):
    # 2.5B tokens 的 id 流 (~10GB) 绝不整体进内存——上一版用 mx.array 一把梭,
    # Metal wired 内存被顶到 31GB, 系统 swap 抖动, 训练卡死在 step 50。
    # 现在: 编码时直接追加写二进制文件, 训练时用 np.memmap 随机读。
    # 附带好处: 编码结果缓存到磁盘, 重启训练不用重新编码 (FORCE_ENCODE=1 强制重编码)
    ids_path = os.environ.get("IDS_FILE", data_file + ".ids")
    meta_path = ids_path + ".meta"
    if os.path.exists(ids_path) and os.environ.get("FORCE_ENCODE") != "1":
        meta = json.load(open(meta_path))
        total_tokens, n_chars = meta["tokens"], meta["chars"]
        print(f"复用已编码语料缓存: {ids_path} ({total_tokens/1e6:.0f}M tokens)", flush=True)
    else:
        total_tokens, n_chars = 0, 0
        tmp = ids_path + ".tmp"
        with open(data_file) as fin, open(tmp, "wb") as fout:
            buf = []
            def flush_buf():
                nonlocal total_tokens, n_chars
                ids = np.fromiter((i for t in tok.encode_batch(buf) for i in t.ids), dtype=np.int32)
                ids.tofile(fout)
                total_tokens += len(ids); n_chars += sum(map(len, buf)); buf.clear()
            for line in fin:
                buf.append(line)
                if len(buf) >= 2000:
                    flush_buf()
            if buf:
                flush_buf()
        os.replace(tmp, ids_path)
        json.dump({"tokens": total_tokens, "chars": n_chars}, open(meta_path, "w"))
    print(f"语料 {n_chars/1e6:.0f}M 字符 → {total_tokens/1e6:.0f}M tokens, vocab={vocab}", flush=True)
    # memmap: OS 按需从 SSD/page cache 调页, 进程常驻内存与语料大小无关
    arr = np.memmap(ids_path, dtype=np.int32, mode="r")
    seq_len = block_size + 1
    batch_seqs = max(1, batch_tokens // seq_len)
    # 梯度累积: 有效 batch 切成 micro-batch 逐个前向+反向, 激活内存 ∝ micro_batch。
    # 教训: 110M 模型 @ BATCH_TOKENS=8192 激活 ~13GB, 与 Ollama 常驻 22GB 叠加顶满 48GB
    # → Metal wait_for_capacity 节流, 训练龟速。MICRO_BATCH=2048 → accum=4,
    # 有效 batch 仍是 8192, 数学等价 (均值的均值 = 总体均值), 实验变量不变。
    micro_batch = int(os.environ.get("MICRO_BATCH", 0)) or batch_tokens
    accum = max(1, batch_tokens // micro_batch)
    micro_seqs = max(1, micro_batch // seq_len)
    # 诚实打印: batch_seqs = 8192 // 513 = 15 (整除丢 7 tok), 每条序列实际贡献
    # seq_len-1=512 个 token → 真·tokens/step = 条数 × 512, 不是名义 batch_tokens。
    # 之前一律打印"8192", ExpD 实际是 15×512=7680 (审计抓出, 差 6.7%, 日志曲线全按名义值算)
    eff_toks = micro_seqs * (seq_len - 1) * accum
    print(f"每步数据量: {accum} × {micro_seqs}条 × {seq_len-1}tok = {eff_toks} tokens/step (名义 {batch_tokens})", flush=True)
    rng = mx.random.key(seed)
    rng_np = np.random.default_rng(seed)  # 偏移抽样用 numpy RNG: 语料 25 亿 token 超过 MLX int32 上限

    model = MiniGPT(vocab, n_embd, n_head, n_layer, block_size,
                    qknorm=qknorm, swiglu=swiglu, tied=tied)
    n_params = sum(v.size for k, v in mpu.tree_flatten(model.state))
    emb = vocab * n_embd * (1 if tied else 2)
    print(f"模型参数: {n_params/1e6:.1f}M  "
          f"(emb {'tied' if tied else 'untied'} 占 {100*emb/n_params:.0f}%)  "
          f"qknorm={qknorm} swiglu={swiglu}")

    def loss_fn(model, x, y):
        logits = model(x)                       # (B,T,V)
        return nn.losses.cross_entropy(logits, y, reduction="mean")

    # MLX 0.32: nn.utils.value_and_grad 包装出 "loss + 对可训练参数的梯度" 的函数
    import mlx.nn.utils as nn_utils
    loss_and_grads = nn_utils.value_and_grad(model, loss_fn)
    opt = optim.AdamW(learning_rate=lr_peak, weight_decay=weight_decay)

    # 验证集: 训练时从不接触的数据。train loss 一直降但 val loss 回升 = 过拟合信号
    val_arr = None
    if val_file:
        with open(val_file) as f:
            vtext = f.read()
        vid = tok.encode(vtext).ids
        val_arr = mx.array(vid, dtype=mx.int32)
        print(f"验证集: {len(vid)/1e6:.1f}M tokens")

    def eval_loss(n_batches=8):
        # no_grad 下只前向不反向, 和训练同样的挖窗口方式
        total, nb = 0.0, 0
        offs = mx.random.randint(0, len(val_arr) - seq_len, (batch_seqs,)).tolist()
        for o in offs[:n_batches]:
            x = val_arr[o:o+seq_len-1][None]
            y = val_arr[o+1:o+seq_len][None]
            # MLX 懒执行: 纯前向本来就不建梯度图, 无需 no_grad
            total += float(nn.losses.cross_entropy(model(x), y, reduction="mean"))
            nb += 1
        return total / max(1, nb)

    log = open(os.path.join(out_dir, "train_log.jsonl"), "a")
    t0 = time.time()
    for step in range(1, total_steps + 1):
        lr = get_lr(step, lr_peak, warmup, total_steps)
        opt.learning_rate = lr
        # 随机挖一个 batch: memmap 上随机读窗口, 每行一条长度 seq_len 的流
        # (模型"无限续写"不卡住的原因: 它根本不知道文档边界)
        # 注意: 偏移上界 25 亿 > MLX int32 上限, mx.random.randint 会静默溢出返回 0,
        # 所以用 numpy RNG (int64) 抽偏移
        loss_sum, grads_acc = 0.0, None
        for _micro in range(accum):
            mb = micro_seqs if accum > 1 else batch_seqs
            offsets = rng_np.integers(0, len(arr) - seq_len, (mb,))
            xs = mx.array(np.stack([arr[o:o+seq_len-1] for o in offsets]))
            ys = mx.array(np.stack([arr[o+1:o+seq_len] for o in offsets]))  # 右移一位=标签
            loss, grads = loss_and_grads(model.state, xs, ys)
            # 立即物化本 micro-batch 的梯度 → 上一层激活被释放回 buffer pool, 内存不随 accum 增长
            mx.eval([g for _, g in mpu.tree_flatten(grads)])
            loss_sum += float(loss)
            if grads_acc is None:
                grads_acc = mpu.tree_map(lambda g: g / accum if hasattr(g, "shape") else g, grads)
            else:
                grads_acc = mpu.tree_map(lambda a, b: a + b / accum, grads_acc, grads)
        grads = grads_acc
        mx.eval(model.state)  # 等异步计算完成再 clip
        # 梯度裁剪: 全局梯度 L2 范数 > 1 时整体缩小, 防止个别 batch 梯度爆炸毁掉训练
        gn_val = float(mx.sqrt(sum(float(mx.sum(g * g)) for _, g in mpu.tree_flatten(grads))))
        if gn_val > 1.0:
            grads = mpu.tree_map(lambda g: g / gn_val if hasattr(g, "shape") else g, grads)
        opt.update(model.state, drop_frozen(grads))   # 冻结 RoPE inv_freq (见 drop_frozen 注释)
        mx.eval(model.state)
        if step % 50 == 0 or step == 1:
            lv = loss_sum / accum
            elapsed = time.time() - t0
            toks_per_s = step * eff_toks / max(elapsed, 1e-9)   # 真·tokens/step, 不是名义值
            extra = ""
            if val_arr is not None and (step % val_every == 0 or step == 1):
                vl = eval_loss()
                extra = f"  val={vl:.3f}"
                print(f"[val] step {step}  val_loss={vl:.4f}  val_ppl={math.exp(min(vl,50)):.1f}", flush=True)
            print(f"step {step:6d}/{total_steps}  loss={lv:.3f}  ppl={math.exp(min(lv,50)):.1f}{extra}  "
                  f"lr={lr:.2e}  {toks_per_s:.0f} tok/s  {elapsed/60:.1f}min", flush=True)
            log.write(json.dumps({"step": step, "loss": lv, "lr": lr, "gn": gn_val}) + "\n")
            log.flush()
            if save_every and step % save_every == 0:
                sub = os.path.join(out_dir, f"step_{step:07d}")
                os.makedirs(sub, exist_ok=True)
                mx.save_safetensors(os.path.join(sub, "model.safetensors"), dict(mpu.tree_flatten(model.state)))
                json.dump({"vocab_size": vocab, "n_embd": n_embd, "n_head": n_head,
                           "n_layer": n_layer, "block_size": block_size, "step": step, **arch_flags},
                          open(os.path.join(sub, "config.json"), "w"))
                print(f"  [ckpt] 中间检查点已存: {sub}", flush=True)

    mx.save_safetensors(os.path.join(out_dir, "model.safetensors"), dict(mpu.tree_flatten(model.state)))
    json.dump({"vocab_size": vocab, "n_embd": n_embd, "n_head": n_head,
               "n_layer": n_layer, "block_size": block_size, **arch_flags},
              open(os.path.join(out_dir, "config.json"), "w"))
    print(f"完成, 用时 {(time.time()-t0)/60:.1f} 分钟, 权重已存到 {out_dir}/model.safetensors")

if __name__ == "__main__":
    main()