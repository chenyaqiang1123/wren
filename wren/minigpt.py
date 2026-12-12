# 阶段1: 从零实现 decoder-only Transformer (MLX 版), 结构与 GPT-2/nanoGPT 完全同构
# 数据流: token id → Embedding → N×[Attention + MLP] → RMSNorm → 输出 logits (vocab_size 维概率分布)
import math
import mlx.core as mx
import mlx.nn as nn

class RMSNorm(nn.Module):
    # 比 LayerNorm 少减均值: 只按向量长度缩放, 更省计算, Llama 系列都在用
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = mx.ones((dim,))
    def __call__(self, x):
        scale = mx.rsqrt(mx.sum(mx.square(x), axis=-1, keepdims=True) / x.shape[-1] + self.eps)
        return x * scale * self.weight

def rope_angles(dim, base=10000.0):
    # RoPE: 把位置信息编码成旋转角度, 每 2 维一组, 频率从 1 到 1/base 递减
    # 作用: attention 得分天然包含"相对距离", 且可外推到训练长度之外
    half = dim // 2
    inv_freq = mx.exp(mx.arange(half, dtype=mx.float32) * (-math.log(base) / half))
    return inv_freq  # (half,)

def apply_rope(x, inv_freq):
    # x: (B, T, H, D_head). 每 2 维视为复数, 旋转角度 = position * inv_freq
    T = x.shape[1]
    angles = mx.arange(T, dtype=mx.float32)[:, None] * inv_freq[None, :]  # (T, half)
    cos, sin = mx.cos(angles)[None, :, None, :], mx.sin(angles)[None, :, None, :]  # (1,T,1,half) 才能和 (B,T,H,half) 广播
    x1, x2 = x[..., 0::2], x[..., 1::2]           # 实部, 虚部
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    return mx.stack([y1, y2], axis=-1).reshape(x.shape)

class CausalSelfAttention(nn.Module):
    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        assert n_embd % n_head == 0
        self.n_head = n_head
        self.head_dim = n_embd // n_head
        self.qkv = nn.Linear(n_embd, 3 * n_embd)   # 一次算出 Q,K,V
        self.proj = nn.Linear(n_embd, n_embd)
        self.dropout = dropout
        self.inv_freq = rope_angles(self.head_dim)
    def __call__(self, x):
        # x: (B, T, n_embd)
        B, T, C = x.shape
        qkv = self.qkv(x).reshape(B, T, 3, self.n_head, self.head_dim)
        q, k, v = qkv[:, :, 0], qkv[:, :, 1], qkv[:, :, 2]  # 各 (B,T,H,D)
        q = apply_rope(q, self.inv_freq)
        k = apply_rope(k, self.inv_freq)
        q, k, v = [mx.transpose(t, (0, 2, 1, 3)) for t in (q, k, v)]  # → (B,H,T,D)
        # 核心公式: softmax(QK^T / sqrt(d)) V, 上三角 mask 禁止看未来
        att = (q @ mx.transpose(k, (0, 1, 3, 2))) / math.sqrt(self.head_dim)
        mask = mx.tril(mx.ones((T, T)))  # 1 允许, 0 屏蔽
        att = mx.where(mask == 1, att, mx.finfo(att.dtype).min)
        att = mx.softmax(att, axis=-1)
        if self.dropout:
            att = mx.dropout(att, self.dropout)
        y = att @ v                                    # (B,H,T,D)
        y = mx.transpose(y, (0, 2, 1, 3)).reshape(B, T, C)
        return self.proj(y)

class MLP(nn.Module):
    # 逐位置的前馈网络: 升维 4 倍 → 非线性 → 降回。模型 2/3 参数在这里
    def __init__(self, n_embd, dropout=0.0):
        super().__init__()
        self.fc = nn.Linear(n_embd, 4 * n_embd)
        self.proj = nn.Linear(4 * n_embd, n_embd)
        self.dropout = dropout
    def __call__(self, x):
        h = nn.gelu(self.fc(x))
        if self.dropout:
            h = mx.dropout(h, self.dropout)
        return self.proj(h)

class Block(nn.Module):
    # 残差流思想: 主干是一条"信息高速公路"(x 不断累加), 每个子层只往上添加修正
    # pre-norm (先归一化再进子层) 训练更稳定
    def __init__(self, n_embd, n_head, dropout=0.0):
        super().__init__()
        self.ln1 = RMSNorm(n_embd)
        self.attn = CausalSelfAttention(n_embd, n_head, dropout)
        self.ln2 = RMSNorm(n_embd)
        self.mlp = MLP(n_embd, dropout)
    def __call__(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x

class MiniGPT(nn.Module):
    def __init__(self, vocab_size, n_embd=384, n_head=6, n_layer=6,
                 block_size=512, dropout=0.0):
        super().__init__()
        self.tok_emb = nn.Embedding(vocab_size, n_embd)
        self.blocks = [Block(n_embd, n_head, dropout) for _ in range(n_layer)]
        self.ln_f = RMSNorm(n_embd)
        self.lm_head = nn.Linear(n_embd, vocab_size, bias=False)  # 投回词表=每个token的分数
    def __call__(self, idx):
        # idx: (B, T) 整数 token → logits: (B, T, vocab_size)
        x = self.tok_emb(idx)
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        return self.lm_head(x)