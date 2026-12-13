# 05 SFT:从"续写机器"到"对话助手"

> 关键脚本:`wren/data/prepare_sft_data.py` `wren/sft.py`
> 数据:[Dolly-15k](https://github.com/databrickslabs/dolly) 人工指令集
> 产物:`ckpt_sft/` val loss 2.692

## 预训练模型缺什么

B1 学完了整个英文互联网的统计规律——它会**续写**一切,但不会**回答**:

```
'### Instruction:\nWhat is a taco?\n\n### Response:\nA taco is a Mexican
 food. Another taco is...'   ← 它开始罗列更多 taco 条目
```

缺的不是知识,是**行为的条件化**:让"下一词预测"在指令语境下
收敛到"回答"而不是"续写"。SFT 就是教这个行为。

## Chat template:给对话一个语法

```
### Instruction:
{user}

### Response:
{assistant}

```

所有训练样本都拼成这个格式,模型学的就是"看到 `### Response:`
之后该生成什么"。推理时同样的拼法——**模板就是协议**,两边必须逐字符一致。

## Loss masking:只学答案,不学问题

一条样本里,问题部分模型**已经看到了**(它是条件,不是目标)。
如果不 mask,模型会浪费容量去学"怎么拼出问题"——而问题是从固定分布
采样的,学它没有信息量:

```python
loss_i = cross_entropy(logits[t-1], ids[t]) * mask[t]
# mask: 问题段 0, 回答段 1
# 均值 = 被 mask 的 token 数(不能除以全长!)
```

## 数据管线:prepare_sft_data.py

```
dolly_triples.json (15k 条, 11 类任务)
  → 拼 chat template
  → bpe_16k 分词, 同时记录 mask
  → sft_train.npy + sft_train_mask.npy   (int32 ids + 0/1 mask)
  → 95/5 切分验证集
```

产物:`sft_train` 3.19M tokens / `sft_val` 94.8K tokens。

## 训练:sft.py

和预训练同构,只有三处不同:

1. **数据**:不再是 memmap 随机窗口,而是**整条样本**按顺序喂
   (样本本来就有边界)
2. **loss**:加权 cross-entropy(见上)
3. **lr**:2e-3 → **6e-4**,只训 ~3 epoch——数据量小 1700 倍,
   大 lr 会把预训练权重冲垮

```bash
.venv/bin/python  -m wren.sft data/sft_train.npy ckpt_sft
# val 2.692 vs 预训练 3.039; 10.8 分钟训完
```

## 为什么 2.69 < 3.04 不矛盾

SFT 的 val loss 是在**回答段**上算的(问题段被 mask),而且对话文本
的熵本来就低——这是不同考卷上的分数,只能纵向比(SFT 前后同一份考卷),
不能横向比。真正的能力跃迁要看探针:B1 只会续写,SFT 后开始回答。

## 副作用预警

SFT 数据只有 15k 条、3.19M tokens——**不到预训练的 0.15%**。
110M 模型在这上面训 3 个 epoch,泛化边界很窄:问了模板外的问题
(比如没有 Response 段的长文对话)行为会漂。这是下一章 LoRA
和后面"数据扩到 50–100K"待办的动机。
## 尾声:同套配方,32k 词表再来一遍

08 章重训词表后,Dolly 用 `bpe_32k.json` 重编码(`TOK_FILE` + `SFT_OUT`
环境变量,产物进 `data/sft32k/`),从 `ckpt_expC` 热启动:

| | 全量 SFT | LoRA r=8 |
|---|---|---|
| val CE | 3.0435 | **3.0403** |
| bits/byte | 0.965 | 0.964 |
| 用时 | 18.9 min | 7.7 min |

注意 **32k 词表的 CE 不能和旧词表 2.692 直接比**——每 token 信息量不同,
必须换算 bits/byte(÷ ln2 ÷ 该词表在 val 上的 bytes/token):旧 4.05 → 0.959,
新 4.51 → 0.965。字节级词表 SFT 无代价,且同样的 Dolly 只花 2.81M
(旧 2.96M)token。LoRA 第三次击败全量,和 16k 时代同一剧本。
