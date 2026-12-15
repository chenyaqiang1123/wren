# 审计修复的回归测试 (2026-06 fix/audit-minimal 分支)。跑法:
#   .venv/bin/python -m pytest tests/ -v
# 每个测试对应一个审计抓出的 bug 或一个必须锁死的行为不变量。
# 需要 mlx-core (模型路径) + data/bpe_32k.json (真实词表路径); 缺哪个就 skip。
import os, math, codecs, json, subprocess
import pytest

mx = pytest.importorskip("mlx.core", reason="mlx-core not installed")
import mlx.utils as mpu
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
TOK32K = os.path.join(ROOT, "data", "bpe_32k.json")

# ---------------------------------------------------------------- MiniGPT 小模型
# 2 层 4 头 32 维, 随机初始化即可 —— 测的是结构等价性, 不是质量。
# head_dim = 32/4 = 8, 偶数 (rope_offset 要求成对旋转)。
def tiny_model():
    from wren.minigpt import MiniGPT
    mx.random.seed(7)   # MiniGPT 不吃 seed 参数, 不种全局种子每次权重都不同
                        # → generate_kv 采样出的 token 不定, 测试会闪断
    return MiniGPT(257, n_embd=32, n_head=4, n_layer=2, block_size=64)

# ---------------------------------------------------------------- ① KV cache prefill mask (P0)
# 旧 forward_kv 对 prefill 也省略 causal mask → 新 token 看见"未来" → 首 token 全错。
# 不变量: forward_kv 的 prefill+逐步解码必须与整序列一次前向 (generate.py 路径) 逐位一致。
def test_forward_kv_matches_full_forward():
    from wren.kvcache import forward_kv
    model = tiny_model()
    ids = list(range(1, 21))          # 20 个 token, 无重复, 任何 mask 错位都会露馅
    x = mx.array([ids])
    full = model(x)                    # (1, T, V) 整序列前向, 数学上正确的参照
    cache = [None] * len(model.blocks)
    logits = forward_kv(model, x[:, :12], 0, cache)     # prefill 12 个
    got = list(logits[0])              # 12 个位置的 logits 全收 (逐位置对 full)
    for j, t in enumerate(ids[12:]):    # 之后逐 token 喂 (T_new==1 分支)
        logits = forward_kv(model, mx.array([[t]]), 12 + j, cache)
        got.append(logits[0, -1])
    for i, t in enumerate(ids):
        a, b = full[0, i], got[i]
        assert a.shape == b.shape
        mx.eval(a, b)
        # prefill 段 (i<12) 同一 kernel 同 shape → 逐位一致, 1e-4 是余量;
        # decode 段放宽到 2e-2: MLX GPU 的 fp32 matmul 按 shape 选 kernel,
        # (1,1,·)@(32,96) 的 matvec 路径与批量 GEMM 有 ~1e-3 量级的精度差
        # (CPU 上实测 1.8e-7, GPU 上 8.3e-4) —— 不是结构 bug, 是 kernel 噪声
        tol = 1e-4 if i < 12 else 2e-2
        assert float(mx.max(mx.abs(a - b))) < tol, f"token {i} (pos) mismatch"

# 单独锁 prefill 内部: prefill 整段的 logits 也要与全序列前向一致 (mask 修的就是这里)
def test_forward_kv_prefill_logits_match():
    from wren.kvcache import forward_kv
    model = tiny_model()
    ids = list(range(1, 21))
    x = mx.array([ids])
    full = model(x)
    cache = [None] * len(model.blocks)
    pre = forward_kv(model, x, 0, cache)          # 一次 prefill 全部 20 个
    mx.eval(full, pre)
    assert float(mx.max(mx.abs(full - pre))) < 2e-4

# ---------------------------------------------------------------- ①b tied 模型走 forward_kv
# 2026-12: chat server 部署 ckpt_sftE (tied=true → lm_head=None) 后每个请求都炸
#   TypeError: 'NoneType' object is not callable  (kvcache.py forward_kv 直调 lm_head)
# 上面的 tiny_model 全是 tied=False, 16 个测试没盖住这条路。锁死:
# tied 模型 forward_kv 与整序列前向逐位一致, 且 head() 对 tied/untied 都正确。
def test_forward_kv_tied_matches_full_forward():
    from wren.kvcache import forward_kv
    from wren.minigpt import MiniGPT
    mx.random.seed(7)
    model = MiniGPT(257, n_embd=32, n_head=4, n_layer=2, block_size=64, tied=True)
    assert model.lm_head is None and model.tied          # 构造方式与 ckpt_sftE 一致
    ids = list(range(1, 21))
    x = mx.array([ids])
    full = model(x)
    cache = [None] * len(model.blocks)
    pre = forward_kv(model, x[:, :12], 0, cache)   # prefill 12 个
    got = [pre[0, i] for i in range(12)]
    for j, t in enumerate(ids[12:]):               # 再逐 token 解码 8 个
        got.append(forward_kv(model, mx.array([[t]]), 12 + j, cache)[0, -1])
    assert len(got) == 20
    for i in range(20):
        a, b = full[0, i], got[i]
        tol = 1e-4 if i < 12 else 2e-2
        mx.eval(a, b)
        assert float(mx.max(mx.abs(a - b))) < tol, f"token {i} mismatch"
    # 权重就是共享那份: head 输出必须等于 x @ tok_emb.weight.T (tied 语义本身)
    h = model.ln_f(mx.zeros((1, 3, 32)))
    mx.eval(h)
    assert float(mx.max(mx.abs(model.head(h) - h @ model.tok_emb.weight.T))) < 1e-6

# ---------------------------------------------------------------- ② generate_kv 返回完整序列
# 旧代码 cur 每步被重置为 1 token, 最后只返回 prompt 尾部 2 个 token。
def test_generate_kv_returns_full_sequence():
    try:
        from tokenizers import Tokenizer
        tok = Tokenizer.from_file(TOK32K)
    except Exception:
        pytest.skip("bpe_32k.json / tokenizers missing")
    from wren.kvcache import generate_kv
    model = tiny_model()
    prompt = "def fib"
    out = generate_kv(model, tok, prompt, max_new=6, temperature=0.0, seed=3)
    assert out.startswith(prompt), f"生成丢了 prompt: {out!r}"
    # decode(out) 的 token 数 = prompt + 6 (byte-level BPE 下 decode 是文本, 用 id 数核)
    n_out = len(tok.encode(out, add_special_tokens=False).ids)
    n_prompt = len(tok.encode(prompt).ids)
    assert n_out >= n_prompt + 5, f"只有 {n_out - n_prompt} 个新 token (应 ~6): {out!r}"

# ---------------------------------------------------------------- ③ inv_freq 冻结
# inv_freq 是 RoPE 常数, 但住在模型树里被 AdamW 当可训练叶子压 weight decay
# (实测 ckpt 里 1.0 → 0.498)。修法: update 前 drop_frozen 过滤掉它的梯度。
# 三条: a) drop_frozen 结构正确 b) 过滤后 3 步训练 inv_freq 纹丝不动
#        c) sanity — 不过滤时 wd 确实会压它 (否则测试锁了个寂寞)
def test_drop_frozen_tree():
    from wren.train import drop_frozen
    # blocks 是 ModuleList → 树里是 list 不是 dict (第一版 drop_frozen 只处理 dict,
    # 整个 blocks 列表原样放行, inv_freq 一个都没滤掉 —— 结构测试必须带 list 层)
    grads = {"tok_emb": 1, "blocks": [{"attn": {"qkv": 2, "inv_freq": 3}},
                                      {"attn": {"inv_freq": 4}, "mlp": 5}]}
    out = drop_frozen(grads)
    assert "inv_freq" not in out["blocks"][0]["attn"]
    assert "inv_freq" not in out["blocks"][1]["attn"]
    assert out["blocks"][0]["attn"]["qkv"] == 2 and out["blocks"][1]["mlp"] == 5
    assert out["tok_emb"] == 1

def _invfreq_steps(model, drop):
    """3 步 AdamW(wd=0.1): 对整树造常数梯度 (qkv 方向随机), 返回两步间 inv_freq 最大变化"""
    import mlx.optimizers as optim
    opt = optim.AdamW(learning_rate=1e-2, weight_decay=0.1)
    def one_step():
        # 按叶子构造数值梯度, 全 0.01 (含 inv_freq —— 真实 value_and_grad 也给它非零梯度,
        # 但 wd 项才是压 inv_freq 的主因: 常数 1.0 的目标被 wd 往 0 拉)
        grads = mpu.tree_map(lambda l: mx.full(tuple(l.shape), 0.01), model.state)
        if drop:
            from wren.train import drop_frozen
            grads = drop_frozen(grads)
        opt.update(model.state, grads)
    before = float(mx.max(mx.abs(model.blocks[0].attn.inv_freq)))
    for _ in range(3):
        one_step()
    mx.eval(model.state)
    after = float(mx.max(mx.abs(model.blocks[0].attn.inv_freq)))
    return before, after

def test_inv_freq_frozen_under_weight_decay():
    before, after = _invfreq_steps(tiny_model(), drop=True)
    assert after == before, f"冻结失败: inv_freq {before} → {after}"

def test_inv_freq_wd_moves_it_sanity():
    """sanity: 同样的步数不过滤 → inv_freq 必须被压小 (证明测试 ③ 测的是真东西)"""
    before, after = _invfreq_steps(tiny_model(), drop=False)
    assert after < before - 1e-6, f"wd 没推动 inv_freq ({before} → {after}), 测试失去意义"

# ---------------------------------------------------------------- ④ 流式 detok
# ByteStreamDetok 修复: feed 返回 list (消费端整碎片一帧)、errors="replace" 不炸。
def test_bytestream_detok_roundtrip():
    from wren.chat_server import ByteStreamDetok
    text = "The 快速 brown 🦊 狐 jumps over 12 只猫. café=café"  # 中文/emoji/组合字符/tab
    d = ByteStreamDetok()
    raw = text.encode("utf-8")
    out = []
    CH = 3   # 碎片比字符小: 半个多字节字符必须被缓冲而不是立刻解码
    for i in range(0, len(raw), CH):
        for s in d.feed(raw[i:i + CH]):
            assert isinstance(s, str)          # 锁 list 契约: 消费端 for d in feed(...)
            out.append(s)
    out.append(d.flush())
    assert "".join(out) == text

def test_detok_invalid_utf8_replaced_not_crash():
    from wren.chat_server import ByteStreamDetok
    d = ByteStreamDetok()
    # \xe4\xb8\xad = 中 被拆两半; 随后 \xff \xfe \xa1 三个非法字节; 再跟 ASCII
    chunks = [b"\xe4\xb8", b"\xad\xff\xfe", b"\xa1 hello", None]
    acc = ""
    for c in chunks:
        if c is None:
            acc += d.flush()
        else:
            for s in d.feed(c):
                acc += s
    assert "中" in acc and "hello" in acc           # 好字节照常流出去
    assert "\ufffd" in acc                          # 坏字节 → U+FFFD, 不是 UnicodeDecodeError

def test_detok_multichunk_fragment_is_one_frame():
    """锁回归: 旧 feed 返回 str → 消费端 `for d in feed(...)` 按字符拆帧, SSE 一帧一字。
    一个完整碎片 (这里 2 个 CJK 字符) 必须恰好 1 帧"""
    from wren.chat_server import ByteStreamDetok
    d = ByteStreamDetok()
    frames = []
    for s in d.feed("中文".encode()):
        frames.append(s)
    assert len(frames) == 1 and frames[0] == "中文"

# ---------------------------------------------------------------- ⑤ piece_to_bytes
# 流式不变量: 一段文本编码成 id 序列后, 每个 id 的逆表字节首尾相接 == 原文 UTF-8。
# 这是 chat_server 流式路径的数学定义 —— 注意不能拿 tok.decode([id]) 当参照:
# 字节级词表里 id 128 的 token 是裸 chr(0x80), decode 会补成 UTF-8 两字节 \xc2\x80,
# 而 piece_to_bytes 还原的是单个真实字节 0x80 (拼接后由增量解码器合成字符)。
def test_piece_to_bytes_streaming_concat():
    from tokenizers import Tokenizer
    from wren.chat_server import piece_to_bytes
    tok = Tokenizer.from_file(TOK32K)
    # 注意别放 \t: 这个 32k 词表的 pre-tokenizer 会把 tab 直接吃掉 (encode 丢字节),
    # 那是训练语料侧的坑; 流式路径只 decode 不 encode, 不受影响
    text = "The 快速 brown 🦊 狐 jumps over 12 只猫. café — done. tabbed words, twice."
    ids = tok.encode(text, add_special_tokens=False).ids
    joined = b"".join(piece_to_bytes(tok, i) for i in ids)
    assert joined == text.encode("utf-8")

def test_piece_to_bytes_vocabulary_char_safe():
    """模型采样出词表外碎片时: BYTE_INV 查不到且 ord>255 的字符跳过, 不再抛 ValueError → 500。
    注意 \u010d 是合法的 GPT-2 字节字母表字符 (= 字节 12), 不算词表外 ——
    BYTE_INV 覆盖所有 chr<256 加 U+0100..U+017C 区段"""
    from wren.chat_server import piece_to_bytes
    class FakeTok:
        def id_to_token(self, tid): return "a\x7f\u0200\U0001F4A9"   # 好字节×2 + 词表外×2
    frag = piece_to_bytes(FakeTok(), 1)
    assert frag == b"a\x7f"

# ---------------------------------------------------------------- ⑥ top_k 阈值语义
# MLX topk 的值是升序 [k-th largest, ..., max] → [0] 恰好是阈值。
# 锁死这个依赖: 若哪天 MLX 改排序方向, 这里先红, 而不是线上悄悄退化成 greedy。
def test_topk_threshold_semantics():
    x = mx.array([0.1, 0.9, 0.3, 0.7, 0.5, 0.2])
    k = 3
    thr = mx.topk(x, k)[0]                        # MLX 升序 → [0] = 第 k 大
    top3 = (-mx.sort(-x))[:k]                     # 降序前 k (mx.sort 没有 descending 参数)
    assert float(thr) == 0.5                      # 阈值 == 第 k 大
    assert float(thr) == float(top3[-1])
    assert all(abs(a - b) < 1e-6 for a, b in zip([float(v) for v in top3], [0.9, 0.7, 0.5]))

# ---------------------------------------------------------------- ⑦ bits/byte
def test_bits_per_byte_matches_manual():
    """eval.bits_per_byte 与手算逐位一致 (文档里 0.751 那类常数的自动化版)"""
    from tokenizers import Tokenizer
    from wren.eval import bits_per_byte   # eval.py 顶层无副作用, main 有 __main__ guard
    tok = Tokenizer.from_file(TOK32K)
    sample = "The quick brown 狐 jumps over 12 只猫. " * 100
    ce = 3.0   # 假想 nats/token
    bpb = bits_per_byte(ce, tok, _write_tmp(sample))
    n_tok = len(tok.encode(sample, add_special_tokens=False).ids)
    n_byte = len(sample.encode("utf-8"))
    assert abs(bpb - ce / math.log(2) * n_tok / n_byte) < 1e-12

import tempfile
def _write_tmp(text):
    fd, p = tempfile.mkstemp(suffix=".txt")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    return p

# ------------------------------------------------- ⑭ 新架构开关 tied/swiglu/qknorm (2026-12 上限系列)
# 老 ckpt 必须继续加载/服务: from_cfg 无 flags → 默认老架构。

def test_from_cfg_no_flags_is_old_arch():
    from wren.minigpt import MiniGPT
    mx.random.seed(3)
    manual = MiniGPT(257, n_embd=32, n_head=4, n_layer=2, block_size=64)
    cfg = {"vocab_size": 257, "n_embd": 32, "n_head": 4, "n_layer": 2, "block_size": 64}
    rebuilt = MiniGPT.from_cfg(cfg)
    rebuilt.update(mpu.tree_unflatten(dict(mpu.tree_flatten(manual.state))))
    x = mx.array([list(range(1, 9))])
    a = manual(x); b = rebuilt(x); mx.eval([a, b])
    assert float(mx.abs(a - b).max()) == 0.0
    keys = {k for k, _ in mpu.tree_flatten(rebuilt.state)}
    assert "lm_head.weight" in keys, "老架构必须有独立 lm_head"

def test_tied_drops_head_and_trains():
    from wren.minigpt import MiniGPT
    mx.random.seed(4)
    m = MiniGPT(257, n_embd=32, n_head=4, n_layer=2, block_size=64, tied=True)
    keys = {k for k, _ in mpu.tree_flatten(m.state)}
    assert not any("lm_head" in k for k in keys)
    import mlx.nn as nn, mlx.nn.utils as nn_utils
    x = mx.random.randint(0, 257, (2, 16)); y = mx.random.randint(0, 257, (2, 16))
    loss_fn = lambda model, x, y: nn.losses.cross_entropy(model(x), y, reduction="mean")
    loss, grads = nn_utils.value_and_grad(m, loss_fn)(m.state, x, y)
    mx.eval([g for _, g in mpu.tree_flatten(grads)])
    # 绑定后输出头梯度必须回流进 tok_emb
    g = grads["tok_emb"]["weight"]
    assert g.shape == (257, 32) and float(mx.abs(g).max()) > 0

def test_swiglu_flag_roundtrip_and_param_parity():
    from wren.minigpt import MiniGPT
    mx.random.seed(5)
    kw = dict(qknorm=True, swiglu=True, tied=True)
    m = MiniGPT(257, n_embd=32, n_head=4, n_layer=2, block_size=64, **kw)
    x = mx.array([list(range(1, 9))])
    o = m(x); mx.eval(o)
    assert o.shape == (1, 8, 257) and float(mx.abs(o).max()) < 1e3  # 前向有限
    flat = mpu.tree_flatten(m.state)
    assert any(k.endswith("up.weight") for k, _ in flat), "swiglu 需要 up 门"
    assert any("q_norm" in k for k, _ in flat)
    assert any("k_norm" in k for k, _ in flat)
    cfg = dict(vocab_size=257, n_embd=32, n_head=4, n_layer=2, block_size=64,
               qknorm=1, swiglu=1, tied=1)
    m2 = MiniGPT.from_cfg(cfg)
    m2.update(mpu.tree_unflatten(dict(flat)))
    o2 = m2(x); mx.eval(o2)
    assert float(mx.abs(o2 - o).max()) == 0.0
