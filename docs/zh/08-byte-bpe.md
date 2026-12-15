# 08 字节级 BPE:词表重生与重训对照

> 关键脚本:`wren/data/build_bpe32.py`
> 产物:`data/bpe_32k.json` + 重训实验 `ckpt_expC/`

## 病理:0.001% 的中文吃掉了 36% 的词表

02 章埋的雷在这里引爆。采样扫描 9.5GB 语料:

```
train_A.txt:  CJK 字频仅 0.001%,但 200MB 内有 712 个唯一汉字
```

中文是**多样性污染**——每个汉字都长得不一样,每篇零星中文文档
贡献几百个新字符。数量稀薄,字母表疯涨。后果:

```
bpe_16k 词表 16384 = 9424 单字符 (5931 个汉字!) + 6960 多字符
```

**36% 的词表预算花在了几乎不出现的汉字上**,而英文高频词、
带空格的词形全被挤出去。实测三宗罪:

1. 词表里以空格开头的 token = **0 个**,编码静默丢空格
2. `容器与渲染` → `['容','器','与','unk','染']`——`渲` 不在 9424
   字母表,变 unk,**不可逆丢失**
3. 无 decoder,batch decode 靠盲插空格猜

## 字节级 BPE:GPT-2 的方案

三件装备:

```python
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=32000,
    initial_alphabet=[chr(b) for b in range(256)],  # ← 256 字节打满
)
tok.train(["data/bpe_corpus.txt"], trainer=trainer)   # 注意第二个参数!
tok.decoder = decoders.ByteLevel()
```

| | 旧 bpe_16k | 新 bpe_32k |
|---|---|---|
| pre_tokenizer | 无 | ByteLevel:正则切段→字节化,空格=`Ġ` 一等公民 |
| 字母表 | 语料采样的 9424 字符 | **全部 256 字节**,任何 UTF-8 都可编码 |
| 未知字符 | unk,不可逆 | 逐字节兜底,`decode(encode(x)) == x` |
| 词表 | 16384 | 32000(embedding 变大,词表成本可忽略) |

训练语料:train.txt 的前 286MB,BpeTrainer 10 秒跑完——
词表统计收敛很快,不需要全量。

## 实测效果

```
'Most children associate sand with one bucket.'
  旧: 10 tok (bu|cket 拆开)    新: 8 tok (' bucket' 整词)

语料 10MB:
  旧  2,470,333 tok   4.048 字节/tok
  新  2,185,972 tok   4.575 字节/tok   → 少 11.5%

'容器与渲染' (新词表): 逐字节兜底, roundtrip 精确还原 ✓
```

### API 踩坑

- `tok.train(files)` 不传 trainer → 静默另起默认 BpeTrainer(vocab 30000)
- `models.BPE()` 没有 `.pre_tokenizer` 属性——pre_tokenizer 属于 Tokenizer 本体
- `BpeTrainer` 没有 `.train()` 方法(0.23.3)

## 重训对照:实验 C

换词表 = 换语言,模型必须重训。设计:

| | 对照 B1(已有) | 实验 C(重训) |
|---|---|---|
| 模型 | 110M (768/12/12) | 同 |
| 语料 | train_A 9.5G ≈1 epoch | train.txt 3.1G,80k 步 ≈0.96 epoch |
| 词表 | bpe_16k | bpe_32k |
| 步数×batch | 287k × 8192 | 80k × 8192 |

### 跨词表的公平度量:bits/byte

不同词表的 val loss **不可直接比**(每 token 长度不同)。
统一单位:每字节比特数 = `loss ÷ ln2 ÷ bytes_per_token`(loss 是 nats)。

B1 中间 checkpoint 用同一协议(eval.py, 32 batches)补测:

| 模型 | 步数 | val loss | bits/byte |
|---|---|---|---|
| B1 旧词表 | 50k | 3.694 | 1.317 |
| B1 旧词表 | 100k | 3.561 | 1.268 |
| B1 旧词表 | 80k(插值) | ≈3.61 | 1.287 |
| **ExpC 新词表** | **80k(终)** | **3.447** | **1.086** |
| B1 旧词表 | 287k(终) | 3.039 | 1.083 |

结论两条:

1. **同样 80k 步**:1.287 → 1.086 bits/byte,**每字节少 15.6% 的比特**
2. **同样最终质量**:ExpC 用 80k 步(655M tokens)就追平了 B1 287k 步
   (2.35B tokens)的 bits/byte(1.086 vs 1.083)——**1/3.6 的计算量**

```bash
IDS_FILE=data/train.txt.ids32k N_LAYER=12 N_EMBD=768 N_HEAD=12 \
BATCH_TOKENS=8192 MICRO_BATCH=2048 LR=2e-3 STEPS=80000 \
WARMUP=2000 VAL_EVERY=5000 SAVE_EVERY=20000 \
python  -m wren.train data/train.txt data/bpe_32k.json ckpt_expC data/val.txt
```

实际用时 587 分钟(9.8 小时, 18.7K tok/s),中途每 20k 步存 checkpoint。

## 这一站的教训

- **词表是从语料里长出来的**:语料的字符多样性直接吃掉词表预算,
  0.001% 的污染可以在 36% 的词表里显形
- **字节级兜底是免费保险**:256 字节字母表让 unk 这个概念消失,
  roundtrip 精确——GPT-2 之后所有现代 LLM 都选了这条路
- **换词表要换算单位**:bits/byte 才是跨词表的通用语言