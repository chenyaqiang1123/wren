# 09 上限系列:35M 参数逼近 110M 的压缩比实验

> 关键脚本:`wren/minigpt.py`(tied/qknorm/swiglu 开关) `wren/train.py` `data/prepare_replay.py`
> 产物:`ckpt_expE/` 35.3M 参数,2.24B tokens,**1.0893 bits/byte**

## 问题

ExpD(35.2M,d=384 L=6)验证集 1.1513 bpb,而 B1(110M,d=768 L=12)当年测到 1.083。
差距 0.068 bpb 里,有多少是**参数量**,有多少是**架构和训练配法**?

拆开 ExpD 的 35.2M:

| 部件 | 参数 | 占比 |
|---|---|---|
| tok_emb + lm_head(untied,32000×384 ×2) | 24.6M | **70%** |
| Transformer 主体 | 10.6M | 30% |

词表吃掉七成参数。上限系列的问题:**同样的 35M 预算,能压到多接近 110M 的水位?**

## Phase 0:三个架构开关

`minigpt.py` 加三个 kwargs,全部默认关(老 ckpt 逐字节兼容):

| 开关 | 做法 | 省/换到什么 |
|---|---|---|
| **tied** | lm_head 复用 tok_emb 权重,输出 `x @ W.T` | 直接省 12.3M 参数(35%) |
| **swiglu** | `silu(fc(x)) * up(x)`,隐层 8d/3 保持参数对齐 | 同参数下更强表达力 |
| **qknorm** | Q/K 各一个 RMSNorm(head_dim),放在 RoPE 之前 | 稳住大 LR 下的注意力 logits |

统一入口 `MiniGPT.from_cfg(cfg)`:config.json 缺键 → False → 老架构,
四处 loader(eval/sft/kvcache/chat_server)全部换用它。

回归坑两个:MLP 重构后老架构悄悄变成 `gelu(silu(z))`(eval 从 1.1513 跳到 1.7993,
靠 stash 对照抓出来);`mlx.nn.linear` 子模块遮蔽了 `nn.linear` 函数(tied 的
`x @ W.T` 要写成矩阵乘)。修复后 expD 复现 **1.1513 逐位一致**,16 个测试过。

## Phase 1:探针矩阵(80M tok,13020 步)

同一 Shape A 起跳,单变量对照,cosine→10%,seed 1337:

| 探针 | 配置 | bpb |
|---|---|---|
| P1 | d384 L6 H6,全开关,LR 2e-4 | 1.3870 |
| P2 | 同上,**LR 1e-3** | 1.2875 |
| P3 | d384 **L12** H6 @1e-3 | 1.2595 |
| **P4** | **d512 L6 H8** @1e-3 | **1.2589** |

P3/P4 打平(Δ0.0006),但 P4 快 33%(62 vs 83 min)——宽度在短训里先兑现,深度吃长训,选 P4 的 shape 进 Phase 2。

**LR 是全场最大杠杆**:+0.10 bpb。nanoGPT 在 124M 上用 6e-4,ExpD 当年 flat 2e-4 从未退火,低估了 35M 模型能吃的学习率。qknorm 是大 LR 能跑的前提。

## Phase 2:ckpt_expE 全量

d512 L6 H8 + 三开关,35.3M 参数,2.24B tokens **整 epoch** = 364,599 步,cosine→10%,906 min(15.1h):

**1.0893 bpb**(loss 3.423,ppl 30.7)

| | 参数 | tokens | bpb |
|---|---|---|---|
| B1 参照 | 110M | 2.35B | 1.083 |
| ExpD | 35.2M | 1.68B | 1.1513 |
| **expE** | **35.3M** | **2.24B** | **1.0893** |

3.1× 的参数差距,收敛到 **0.006 bpb**。tied 省下的 12.3M 全部给了 body,宽度 + 正确 LR + 整 epoch 数据,吃掉了差距的九成。

一个容易踩的口径坑:实际步长是 **6144 tok/step** 不是名义 8192(micro_seqs = 2048//513 = 3,窗口要留 1 个 token 做标签),按 7680 算步数会只跑 0.8 epoch。

## Phase 3:SFT v2 + 防遗忘

Replay 混合法,`data/prepare_replay.py` 一条命令:sft.py 零改动。

从预训练语料随机切 25% 等长 token 流(701k,固定 seed),拼到 sft_train.npy 后面,mask 全 1(LM 式整段计损);SFT 数据本身 response 计损。混合后 54% token 计损:

| SFT 版 | base | 数据 | val.txt bpb |
|---|---|---|---|
| sft32k_expD | ExpD | 2.81M 纯 SFT | 1.332 |
| **sftE** | expE | 2.81M + 0.70M replay | **1.3122** |

SFT 本身 4.6 min 跑完(571 步/epoch × 3)。replay 同时是防遗忘保险:闲聊能力的下限被预训练分布钉住。

## 结论

| 来源 | 贡献 (bpb) |
|---|---|
| 正确的 LR (2e-4→1e-3) + qknorm | ~0.10(探针口径) |
| 宽度 d384→d512 | ~0.03(探针口径) |
| tied + swiglu + 整 epoch 数据 | 1.1513→1.0893 的剩余部分 |

上限系列的启示:**小模型的第一瓶颈往往不是参数,是训练配法**。70% 参数挂在 untied 输出头上、LR 只开到 1e-3 时代的 1/5——先修配法,再谈规模。

线上:`com.minigpt.chatserver` 已切 ckpt_sftE,:8012 提供 OpenAI 兼容接口。