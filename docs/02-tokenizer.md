# 02 Tokenizer: BPE from First Principles and a 16K Vocabulary

> Script: `wren/data/build_bpe32.py` (byte-level version in [08](08-byte-bpe.md))
> Artifact: `data/bpe_16k.json`
>
> 🌐 English | [简体中文](zh/02-tokenizer.md)

## Why a tokenizer at all

The model only knows integers. The tokenizer is the bidirectional map
between text ↔ integer sequences, and it decides:

- **Vocabulary size**: rows of the embedding matrix; affects parameters
  and softmax cost
- **Compression ratio**: characters per token → how much text fits in the
  same context window
- **Training efficiency**: 13% better compression means the model reads
  13% more text for the same number of steps

## BPE, from alphabet to vocabulary

Byte Pair Encoding is astonishingly simple — **count adjacent symbol
pairs, merge the most frequent one**:

```
start: alphabet = every character in the corpus (ours: 9424)
loop 6959 times:
  1. count frequency of every adjacent pair (a, b)
  2. merge the most frequent pair into a new symbol "ab"
  3. until the vocabulary reaches its target size (16384)
```

After training, frequent words like `container` have been merged into
single tokens; rare words keep more fragments — **BPE is a
data-driven "dictionary + suffix rules"**.

Vocabulary anatomy (measured on `bpe_16k.json`):

```
16384 = 9424 single chars (5931 of them Chinese!) + 6960 multi-char tokens
      = 256 ASCII/Latin + 6959 merges
```

Those 5931 Chinese characters leaked through corpus cleaning. They are
a **time bomb** — see chapter 08.

## What encoding actually does

```python
tok = Tokenizer.from_file("data/bpe_16k.json")
tok.encode("Container To Render")
# ids = [9930, 9748, 9427, 10162, 50, 9433, 9579]
# pieces = ['Con', 'tain', 'er', 'To', 'R', 'en', 'der']
```

Nineteen characters became 7 ids — **so where did the two spaces go?**
The heart of the case, revealed below.

## Three sins of the old vocabulary (all confirmed later)

1. **Dropped spaces**: tokens starting with a space = **0 out of 16384**.
   BPE without a pre-tokenizer merges over the raw string; `" "` never
   became a standalone token, and the batch decoder can only *blindly*
   re-insert spaces between adjacent pieces → `"Con tain er To R en der"`
   with huge fragments.
2. **Silent unk**: `容器与渲染` → `['容','器','与','unk','染']`.
   `渲` (U+6E32) was never in the 9424-char alphabet (the alphabet was
   itself sampled, not complete) → mapped to unk, **irreversible loss**.
3. **Irreversible decode**: no decoder; encode→decode loses information,
   piece boundaries carry no space/position info. Everything is guessed.

## First rescue on the inference side: the detokenizer surgery

Instead of retraining, patch the decode side: HF batch decode turns
`['Con','tain','er']` into `"Con tain er"`. The fix (inside
`wren/chat_server.py`, chapter [07](07-inference.md)):

- stream each piece and use a **word-frequency language model + dynamic
  programming** to decide which adjacent pieces glue back together:
  `"Con"+"tain"+"er"` is high-probability as one word → glue
- the frequency table comes from the corpus itself: `wren/data/build_wordfreq.py`
  scans 400MB of training text into a Counter of 400k frequent words
  (1.65B word instances)
- five gates against bad glues: function-word protection, number rules,
  opening-bracket exception, punctuation glues left only…

It works well but doesn't cure the disease — **the cure is a new
vocabulary**: chapter 08.

## Summary

| Concept | One line |
|---|---|
| BPE | repeatedly merge the most frequent adjacent pair; data-driven vocabulary |
| pre_tokenizer | the pre-splitter that feeds segments into BPE (old vocab: none) |
| unk | fallback for characters outside the alphabet (lossy!) |
| compression | chars/token; drives context utilization and training efficiency |