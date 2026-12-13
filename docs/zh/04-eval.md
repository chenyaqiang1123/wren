# 04 评估:val loss、探针与对照

> 关键脚本:`wren/eval.py` `wren/generate.py`

评估分三层,从硬到软:

## A. 验证集困惑度(val loss / ppl)

最客观的语言建模指标。`val.txt` 32M 字符从头到尾没进过训练:

```python
def val_ppl(model, tok, val_file, max_batches=32, block=512):
    # 随机挖窗口, no_grad 前向, cross_entropy 取均值
```

- **ppl = exp(loss)**:模型平均在词表的多少分之一里犹豫
- ppl=1 → 完全确定;ppl=vocab → 一无所知(等于随机)
- 和训练曲线对照:train 一直降、val 回升 = 过拟合

**跨词表比较的坑**:不同分词器的 loss 单位不同(每个 token 不一样长)!
统一度量是 **bits/byte = loss ÷ ln2 ÷ bytes_per_token**(loss 是 nats;eval.py
里做了 ln2 换算——旧版表格漏了这一步,把 nats/byte 标成了 bits/byte,×1.4427
修正数值,排名不变):

| 模型 | val loss | bytes/tok | bits/byte |
|---|---|---|---|
| B1 旧词表 287k 步 | 3.039 | 4.048 | 1.083 |
| B1 @ step 100k | 3.561 | 4.048 | 1.268 |
| B1 @ step 50k | 3.694 | 4.048 | 1.317 |

这张表是 [08 章](08-byte-bpe.md)重训实验的对照组。

## B. 固定提示词探针

人工设计的探针,覆盖常识/算术/代码/文学:

```
'Once upon a time,'      → 文学腔学会没有?
'17 * 23 ='              → 算术是背的还是算的?
'def fibonacci'          → 代码结构?
```

探针的价值不在分数,在**哪里先学会、哪里还不会**——直接指导数据配比。
比如算术探针在 50k 步就"像会的"(输出格式对),但换个数字就错——
它学到的是数字共现统计,不是算法。

## C. 跨 checkpoint 对照

同一个提示词,不同 checkpoint 并排放,看进化方向:

```
baseline 150M:  'Once upon a time, the history of...'     (复读网页腔)
B1 2.35B:       'Once upon a time, the launch of the...'  (叙事结构出现)
SFT 之后:        会回答问题了,而不是只会续写
```

## 评估纪律

- **val 文件只进 eval,不进训练**(数据缩放实验时 train_A 扩到 9.5GB,
  val.txt 是另切的)
- 中间 checkpoint 也要能单独评:`eval.py ckpt_expB/step_0050000 ...`
- loss 好得反常时先怀疑评估泄漏,再庆祝