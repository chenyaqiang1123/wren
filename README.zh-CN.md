# wren 🐦

[English](README.md) | **简体中文**

> **一只 110M 的鸟,唱出整条流水线的完整曲目。**
> 鹪鹩(wren)是北美最小的鸟,体重不到麻雀一半,
> 却能唱出 150 多种曲目——叫声的复杂度与体型完全不成比例。
> 这个小语言模型也一样:参数小,但数据、分词、预训练、评估、
> SFT、LoRA、量化、部署,**一个环节都不缺**。

# 从零训练一个小语言模型 (Apple Silicon / MLX)

一台 48GB 的 Mac,从零开始,把一个小语言模型**完整地**训练出来:
下载语料 → 清洗去重 → 训练 BPE 分词器 → 预训练 → 评估 → SFT 对话微调 →
LoRA → 量化 → KV-cache 流式推理服务器 → 接入聊天客户端 → 字节级分词器重生。

没有一行是黑盒:每一步都从原理讲到代码,每个决定都有对照实验背书。

## 最终形态

一个 **110M 参数**的 decoder-only 模型,经过 SFT 后能在本地 Mac 上
流式对话,以 OpenAI 兼容的 SSE 接口挂进任意聊天客户端——
整个推理栈(采样、KV-cache、detokenizer、HTTP 服务)都是手写 stdlib。

## 成绩单

### 预训练(验证集 32M tokens,val loss 越低越好)

| 实验 | 参数量 | tokens | val loss | 说明 |
|---|---|---|---|---|
| baseline | 23.2M | 150M | 3.421 | 首版 smoke run |
| B-fast | 54.5M | 150M | 3.360 | 加宽加深 |
| ExpA | 23.2M | 2.53B | 3.288 | 数据缩放:2B+ tokens |
| **B1** | **110M** | **2.35B** | **3.039** | 最终预训练模型 |
| **ExpC** | 110M | 0.66B | 3.447 | **字节级 32K 词表**:0.753 bits/byte,1/3.6 计算量追平 B1 |

### SFT / LoRA(同验证集)

| 方法 | 可训练参数 | val loss | 耗时 |
|---|---|---|---|
| 全参 SFT | 110M (100%) | 2.692 | 10.8 min |
| **LoRA** | **1.18M (1.06%)** | **2.687** | **6.8 min** |

LoRA 用 1% 的可训练参数打平了全参微调。

### 量化(MLX `nn.quantize`, group_size 64)

| 精度 | 体积 | val loss | 代价 |
|---|---|---|---|
| fp32 | 441 MB | 2.6908 | — |
| 8-bit | 124 MB | 2.6904 | ≈0 |
| 4-bit | 69 MB | 2.7112 | +0.02,体积 1/6.4 |

### 分词器(10MB 语料实测)

| | 旧 bpe_16k | 新 bpe_32k(字节级) |
|---|---|---|
| 压缩率 | 4.03 字符/tok | **4.56 字符/tok** (-11.5%) |
| 空格 | 编码时静默丢弃 | `Ġ` 一等公民 |
| 未知字符 | 变 `unk`,不可逆 | 256 字节兜底,精确 roundtrip |
| 模型 val bits/byte | 0.751(287k 步) | **0.753(80k 步,1/3.6 计算量)** |

## 流水线全景

```
FineWeb-Edu (parquet shards)
   │  clean_data.py     质量分≥2.5, 长度过滤, 行重复/乱码过滤, MinHash+LSH 去重
   │  merge_dedup.py    全局 SHA1 精确去重, \n\n\n 文档分隔
   ▼
train.txt 3.1GB / train_A.txt 9.5GB  (干净英文语料)
   │
   ├─ build BPE 16K ────────────┐
   ▼                            ▼
minigpt.py + train.py ──► ckpt_expB (110M, 2.35B tokens, val 3.039)
   │                            │
   │  eval.py                   │  prepare_sft_data.py (Dolly-15k, chat template)
   │                            ▼
   │                     sft.py / lora.py ──► ckpt_sft / ckpt_lora
   │                            │
   │  quantize_demo.py          │  chat_server.py (KV-cache + SSE + detok DP)
   ▼                            ▼
ckpt_sft_q4 (69MB)        launchd 常驻 :8012 ──► dsh 聊天客户端
```

## 章节目录

| 章 | 内容 | 关键脚本 |
|---|---|---|
| [01 数据](docs/zh/01-data.md) | FineWeb-Edu 下载、质量清洗、两级去重 | `wren/data/clean_data.py` `wren/data/merge_dedup.py` |
| [02 分词器](docs/zh/02-tokenizer.md) | BPE 从零原理、16K 词表、后来的病理解剖 | `wren/data/build_bpe32.py` |
| [03 预训练](docs/zh/03-pretrain.md) | MiniGPT 架构、训练循环、数据/规模缩放实验 | `wren/minigpt.py` `wren/train.py` |
| [04 评估](docs/zh/04-eval.md) | val loss、探针续写、跨实验对照 | `wren/eval.py` `wren/generate.py` |
| [05 SFT](docs/zh/05-sft.md) | chat template、loss masking、Dolly-15k | `wren/data/prepare_sft_data.py` `wren/sft.py` |
| [06 LoRA](docs/zh/06-lora.md) | 低秩适配原理、1.06% 参数打平全参 | `wren/lora.py` |
| [07 推理与部署](docs/zh/07-inference.md) | 量化、KV-cache、流式 detok、SSE 服务器 | `wren/quantize_demo.py` `wren/kvcache.py` `wren/chat_server.py` |
| [08 字节级 BPE](docs/zh/08-byte-bpe.md) | 词表污染病理、GPT-2 方案、重训对照实验 | `wren/data/build_bpe32.py` |

英文版章节见 [docs/](docs/),两版同构;主 README 为 [English](README.md)。

## 仓库结构

```
├── wren/                  Python 包
│   ├── minigpt.py         模型架构(唯一被全员依赖的核心)
│   ├── train.py           预训练循环
│   ├── sft.py  lora.py    指令微调:全参与低秩
│   ├── eval.py  generate.py   验证 loss 与探针 / 采样
│   ├── kvcache.py         KV-cache 增量解码
│   ├── chat_server.py     OpenAI 兼容 SSE 服务器
│   ├── quantize_demo.py   4/8-bit 分组量化
│   ├── makesmall.py       调试工具(缩配置)
│   └── data/              数据管线
│       ├── download_shards.py   FineWeb-Edu 拉取
│       ├── clean_data.py        质量/乱码过滤 + MinHash 去重
│       ├── merge_dedup.py       全局 SHA1 精确去重
│       ├── build_bpe32.py       字节级 BPE 训练器
│       ├── build_wordfreq.py    detok 词频表
│       └── prepare_sft_data.py  Dolly-15k → 带 mask 训练数组
├── scripts/               实验驱动(shell)
├── docs/  docs/zh/        八章教程,英文 + 中文
├── README.md  README.zh-CN.md
└── pyproject.toml
```

一切都在仓库根目录以 `python -m wren.<模块>` 运行(`pip install -e .` 亦可)。

## 快速开始

```bash
# 环境: Apple Silicon Mac, Python 3.11+
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/pip install -e .   # optional; -m works from repo root

# 1. 数据 (需要 ~45GB 磁盘; parquet 分片从 HF 下载)
.venv/bin/python  -m wren.data.download_shards
.venv/bin/python  -m wren.data.clean_data            # parquet → clean_*.txt
.venv/bin/python  -m wren.data.merge_dedup data/train_A.txt data/clean_2016.txt data/clean_2022.txt

# 2. 分词器 + 预训练
.venv/bin/python  -m wren.train data/train_A.txt data/bpe_16k.json ckpt_expB data/val.txt
#    环境变量: N_LAYER=12 N_EMBD=768 N_HEAD=12 STEPS=287000 BATCH_TOKENS=8192 ...

# 3. 评估
.venv/bin/python  -m wren.eval ckpt_expB data/bpe_16k.json data/val.txt

# 4. SFT (Dolly-15k) + LoRA
.venv/bin/python  -m wren.data.prepare_sft_data
.venv/bin/python  -m wren.sft  data/sft_train.npy ckpt_sft
.venv/bin/python  -m wren.lora data/sft_train.npy ckpt_lora

# 5. 聊天服务器 (OpenAI 兼容 SSE, :8012)
.venv/bin/python  -m wren.chat_server ckpt_sft 8012
curl http://127.0.0.1:8012/v1/chat/completions \
  -d '{"model":"minigpt-sft","messages":[{"role":"user","content":"What is a taco?"}],"stream":true}'
```

## 硬件与工程笔记

- **单卡 Metal**:48GB 统一内存。110M 模型 + BATCH_TOKENS=8192 激活约 13GB;
  与常驻服务叠加时用 `MICRO_BATCH=2048` 梯度累积,数学等价、内存减半。
- **2.5B tokens 的 id 流 (~10GB)** 不能整体进内存:编码时流式写 int32 二进制,
  训练时 `np.memmap` 随机读窗口,常驻内存与语料大小无关。
- 训练吞吐参考:M4 Max 级 110M 模型约 21K tok/s,2.35B tokens 约 30 小时。
- 随机偏移抽样用 numpy int64 RNG——语料 token 数超过 MLX int32 上限时
  `mx.random.randint` 会静默溢出返回 0。

## 参考

- 整体路线参考 [luka0x12/Lyra](https://github.com/luka0x12/Lyra)(326M 参数全流程)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 语料
- [Dolly-15k](https://github.com/databrickslabs/dolly) SFT 数据

## License

MIT