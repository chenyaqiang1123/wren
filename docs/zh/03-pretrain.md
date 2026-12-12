# 03 预训练:MiniGPT 架构与训练循环

> 关键脚本:`wren/minigpt.py`(模型) `wren/train.py`(训练循环)
> 产物:`ckpt_expB/` 110M 参数,2.35B tokens,val loss 3.039

## 模型:decoder-only Transformer

`wren/minigpt.py` 约 200 行,一个标准 GPT 家族解码器:

```
x (B,T) → token embedding + position embedding(RoPE 旋转在 attention 内)
  → [RMSNorm → causal self-attention → +residual
     RMSNorm → MLP(升4倍宽 → 门控激活 → 降回) → +residual] × n_layer
  → RMSNorm → LM head (T,V)
```

每个组件的存在理由:

| 组件 | 替代了什么 | 为什么 |
|---|---|---|
| **causal mask** | — | 位置 t 只能看 ≤t,训练时一次前向算完所有位置的"下一词预测"而不作弊 |
| **RoPE** |  learned position embedding | 位置信息编码成旋转角,外推到更长 context 不崩 |
| **RMSNorm**(pre-norm) | LayerNorm | 更简单(不减均值),pre-norm 让残差主路恒通,深层稳定 |
| **门控 MLP** | 普通 FFN | SwiGLU 风格,同参数量下表达力更强 |
| **cross-entropy** | — | 每个位置对词表做 softmax,惩罚真实下一 token 的概率 |

训练目标一句话:**无限续写的完形填空**——随机挖 512-token 窗口,
右移一位就是标签,模型在 16384 个候选里猜下一个 token。

## 训练循环:一步的完整闭环

```
取 batch(随机偏移挖窗口) → 前向算 loss → 反向算梯度
→ 梯度裁剪(L2 范数 >1 缩放) → AdamW 更新 → 清零
```

超参直觉(都写在 `wren/train.py` 注释里):

- **lr**:每步迈多大;warmup 几百步从 0 爬升防初始梯度踩坏;
  cosine decay 降到峰值的 10% 精修
- **weight_decay 0.1**:惩罚大权重,正则化
- **BATCH_TOKENS 8192**:每步 8192 个 token 的梯度平均

## 三个决定成败的工程点

### 1. 流式编码落盘

9.5GB 语料 → 2.35B tokens,ids 用 int32 存是 **10GB**——绝不能进内存
(第一版用 `mx.array` 一把梭,Metal wired 内存顶到 31GB,系统 swap 抖动,
训练卡死在 step 50)。现在的做法:

```python
# 编码:逐行 encode_batch, 直接追加写二进制
ids.tofile(fout)
# 训练:memmap, OS 按需从 SSD/page cache 调页
arr = np.memmap(ids_path, dtype=np.int32, mode="r")
offsets = rng_np.integers(0, len(arr) - seq_len, (mb,))
```

常驻内存与语料大小无关,重启训练不用重新编码。

### 2. 梯度累积省激活内存

110M 模型 @ 8192 tokens/step 的激活要 ~13GB,和常驻服务叠加顶满 48GB
→ Metal 节流训练龟速。`MICRO_BATCH=2048` 切成 4 个 micro-batch 逐个
前向+反向,梯度累加——**均值的均值 = 总体均值**,数学等价,内存减半。

### 3. int64 偏移抽样

语料 2.35B tokens 超过 MLX int32 上限,`mx.random.randint` 抽样
**静默溢出返回 0**(所有 batch 都挖开头!)。改用 numpy int64 RNG。
静默溢出的 bug 不报错、不回 NaN——loss 曲线只会"好得反常"。

## 缩放实验阶梯

| 实验 | 参数 | tokens | val loss | 验证了什么 |
|---|---|---|---|---|
| baseline | 23.2M | 150M | 3.421 | 管道通了 |
| B-fast | 54.5M | 150M | 3.360 | 加宽加深有用 |
| ExpA | 23.2M | 2.53B | 3.288 | **数据缩放**:同模型 ×17 tokens |
| **B1** | **110M** | **2.35B** | **3.039** | 模型和数据一起上 |

B1 配置:`N_LAYER=12 N_EMBD=768 N_HEAD=12`,LR 2e-3 cosine,
287k 步 × 8192 = 2.35B tokens,21K tok/s,约 30 小时。

## 训练时你在看什么

- **train loss 曲线**:平滑下降 = 健康;尖峰 = lr 大了/坏 batch
- **val loss**:训练时从不接触的数据,train 降 val 升 = 过拟合信号
- **ppl = exp(loss)**:"平均在词表的多少分之一里犹豫",随机猜 = 16384
- 每 50 步打一行,每 5k 步验一次,每 20k 步存 checkpoint(长训练防崩)