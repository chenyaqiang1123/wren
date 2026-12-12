# 01 数据:从 parquet 分片到 9.5GB 干净语料

> 关键脚本:`wren/data/download_shards.py` `wren/data/clean_data.py` `wren/data/merge_dedup.py`

语料决定模型的天花板——模型架构的差距可以用规模换,数据的差距没有。
这一站解决三个问题:**哪来的数据、怎么洗、怎么保证不重复**。

## 来源:FineWeb-Edu

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) 是
HuggingFace 从 96 个 CommonCrawl 快照里,用一个小分类器(以 Llama-3 70B 的
教育质量评分为标签训练)筛出来的"教科书级"网页文本。每个分片自带
`edu_score`,我们只用高分段。

```bash
.venv/bin/python  -m wren.data.download_shards   # 拉 parquet 分片
```

## 清洗:clean_data.py

对每个 parquet 分片做四层过滤,输出 `\n\n\n` 分隔的纯文本:

1. **质量分**:`edu_score >= 2.5`(低分文档是导航页、cookie 墙、SEO 垃圾)
2. **长度**:200 ~ 50,000 字符(太短没信息,太长是多页拼合)
3. **行重复**:同一行在文档内反复出现 → 模板页/侧栏垃圾,丢弃
4. **乱码**:非字母数字字符占比过高 → 编码坏页,丢弃

外加 **MinHash + LSH 近似去重**:每篇文档算 128 个 MinHash 指纹,
局部敏感哈希分桶,同桶的文档对做 Jaccard 相似度,超阈值丢一份。
这抓的是"改写级"重复(同一个新闻稿 50 个网站转发,字字不同但内容相同)。

## 全局精确去重:merge_dedup.py

分片内去重只管住了分片之间;合并所有干净分片时再做一层:

```bash
.venv/bin/python  -m wren.data.merge_dedup data/train_A.txt data/clean_2016.txt data/clean_2022.txt
```

对每篇文档(按 `\n\n\n` 切)做归一化后取 SHA1,全局字典判重。
精确去重 + 近似去重双保险。

## 最终语料

| 文件 | 大小 | 用途 |
|---|---|---|
| `train.txt` | 3.1 GB | 清洗前缀,后续实验的主语料 |
| `train_A.txt` | 9.5 GB | 全量,预训练 B1 用(~2.35B tokens) |
| `val.txt` | 32 MB | 验证集,从头到尾没进过训练 |

## 踩过的坑

- **文档边界**:训练时随机挖 512-token 窗口,窗口会跨文档——这是有意的
  ("无限续写"不卡住的原因:模型根本不知道文档边界),但要求文档分隔符
  干净,所以统一用 `\n\n\n`。
- **中文污染**:清洗后语料里 CJK 字频只有 0.001%,但 200MB 内就有
  712 个**唯一**汉字——每篇零星中文文档贡献几百个新字符。
  这个"多样性污染"在分词器一站引爆,见 [08 章](08-byte-bpe.md)。
- **编码产物不能进内存**:9.5GB 语料编码后 id 流 ~10GB,训练用
  `np.memmap` 按需调页,详见 [03 章](03-pretrain.md)。

## 数据缩放的直觉

同样的模型,数据从 150M tokens 加到 2.35B tokens,val loss 3.42 → 3.04。
Chinchilla 定律告诉我们小模型应该喂相对更多的 token——110M 模型配
2.35B tokens(约 21 tokens/参数)是偏保守的下限,收益仍然显著。