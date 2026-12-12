# 01 Data: From Parquet Shards to 9.5GB of Clean Corpus

> Scripts: `wren/data/download_shards.py` `wren/data/clean_data.py` `wren/data/merge_dedup.py`
>
> 🌐 English | [简体中文](zh/01-data.md)

The corpus sets the model's ceiling. Architecture gaps can be traded for
scale; data gaps cannot. This stage answers three questions: **where the
data comes from, how it is cleaned, and how duplicates are eliminated**.

## Source: FineWeb-Edu

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) is
HuggingFace's "textbook-quality" web text: 96 CommonCrawl snapshots filtered
by a small classifier trained on Llama-3 70B quality grades. Every shard
ships with an `edu_score`; we keep only the high band.

```bash
.venv/bin/python  -m wren.data.download_shards   # fetch parquet shards
```

## Cleaning: clean_data.py

Four filters per shard, emitting `\n\n\n`-separated plain text:

1. **Quality score**: `edu_score >= 2.5` (low scores are nav pages,
   cookie walls, SEO spam)
2. **Length**: 200 – 50,000 characters (too short carries no signal,
   too long is multi-page concatenation)
3. **Line repetition**: a line repeated within a document → template-page
   junk, dropped
4. **Garbled text**: high non-alphanumeric ratio → broken encoding, dropped

Plus **MinHash + LSH near-duplicate detection**: each document gets 128
MinHash fingerprints, bucketed by locality-sensitive hashing; documents
sharing a bucket are compared by Jaccard similarity, and the loser is
dropped. This catches *paraphrase-level* duplicates (the same press
release syndicated across 50 sites — different words, same content).

## Global exact dedup: merge_dedup.py

In-shard dedup only covers one shard. When merging all clean shards:

```bash
.venv/bin/python  -m wren.data.merge_dedup data/train_A.txt data/clean_2016.txt data/clean_2022.txt
```

Each document (split on `\n\n\n`) is normalized and SHA1-hashed against a
global dict. Exact dedup + near dedup = double insurance.

## Final corpus

| File | Size | Role |
|---|---|---|
| `train.txt` | 3.1 GB | clean prefix, corpus for later experiments |
| `train_A.txt` | 9.5 GB | full set, used for pretrain B1 (~2.35B tokens) |
| `val.txt` | 32 MB | validation set, never trained on |

## Traps we stepped in

- **Document boundaries**: training digs random 512-token windows that
  straddle documents. This is intentional — the model never learns where
  documents end, so generation never stalls at a boundary. But it demands
  clean separators, hence the uniform `\n\n\n`.
- **CJK contamination**: CJK is only 0.001% of the cleaned corpus by
  frequency, yet 200MB of it contains 712 *unique* Chinese characters —
  each stray Chinese document contributes hundreds of new characters.
  This "diversity contamination" later detonated inside the tokenizer,
  see [08](zh/08-byte-bpe.md).
- **The id stream won't fit in memory**: 9.5GB of text encodes to ~10GB
  of ids; training reads it through `np.memmap`. Details in
  [03](zh/03-pretrain.md).

## Data-scaling intuition

Same model, 150M → 2.35B tokens: val loss 3.42 → 3.04. Chinchilla says
small models deserve relatively *more* tokens; 110M parameters at 2.35B
tokens (~21 tokens/parameter) is a conservative floor — and it still paid
off handsomely.