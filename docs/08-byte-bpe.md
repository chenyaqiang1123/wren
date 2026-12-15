# 08 Byte-level BPE: A Vocabulary Rebirth and a Retrain Experiment

> Script: `wren/data/build_bpe32.py`
> Artifacts: `data/bpe_32k.json` + retrain experiment `ckpt_expC/`
>
> 🌐 English | [简体中文](zh/08-byte-bpe.md)

## The pathology: 0.001% Chinese ate 36% of the vocabulary

The bomb planted in chapter 02 detonates here. A sampling scan of the
9.5GB corpus:

```
train_A.txt: CJK is only 0.001% by frequency, yet 200MB contains
712 unique Chinese characters
```

Chinese is a **diversity contamination** — every character is shaped
differently; each stray Chinese document contributes hundreds of new
characters. Thin in volume, ravenous in alphabet. Consequences:

```
bpe_16k vocab 16384 = 9424 single chars (5931 Chinese!) + 6960 multi-char
```

**36% of the vocabulary budget was spent on characters that almost never
appear**, while high-frequency English words and space-prefixed forms got
squeezed out. Three confirmed sins:

1. tokens starting with a space = **0 of 16384**; encoding silently
   drops spaces
2. `容器与渲染` → `['容','器','与','unk','染']` — `渲` wasn't in the
   9424-char alphabet → unk, **irreversible loss**
3. no decoder; batch decode guesses space placement blindly

## Byte-level BPE: the GPT-2 recipe

Three pieces of equipment:

```python
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=32000,
    initial_alphabet=[chr(b) for b in range(256)],  # ← all 256 bytes
)
tok.train(["data/bpe_corpus.txt"], trainer=trainer)   # note the arg!
tok.decoder = decoders.ByteLevel()
```

| | Old bpe_16k | New bpe_32k |
|---|---|---|
| pre_tokenizer | none | ByteLevel: regex segmentation → byte-ify; space = `Ġ`, first-class |
| alphabet | 9424 chars sampled from corpus | **all 256 bytes**; any UTF-8 encodable |
| unknown chars | unk, irreversible | byte-wise fallback; `decode(encode(x)) == x` |
| vocab | 16384 | 32000 (bigger embedding; vocab cost is negligible) |

Training corpus: the first 286MB of train.txt; BpeTrainer finished in 10
seconds — vocabulary statistics converge fast; the full corpus isn't
needed.

## Measured results

```
'Most children associate sand with one bucket.'
  old: 10 tok (bu|cket split)    new: 8 tok (' bucket' whole word)

10MB of corpus:
  old  2,470,333 tok   4.048 bytes/tok
  new  2,185,972 tok   4.575 bytes/tok   → 11.5% fewer tokens

'容器与渲染' (new vocab): byte-wise fallback, exact roundtrip ✓
```

### API traps

- `tok.train(files)` without a trainer → silently spawns a default
  BpeTrainer (vocab 30000)
- `models.BPE()` has no `.pre_tokenizer` — pre_tokenizer belongs to the
  Tokenizer itself
- `BpeTrainer` has no `.train()` method (0.23.3)

## The retrain experiment: C

New tokenizer = new language; the model must be retrained. Design:

| | Control B1 (already done) | Experiment C (retrain) |
|---|---|---|
| Model | 110M (768/12/12) | same |
| Corpus | train_A 9.5G ≈1 epoch | train.txt 3.1G, 80k steps ≈0.96 epoch |
| Vocab | bpe_16k | bpe_32k |
| Steps × batch | 287k × 8192 | 80k × 8192 |

### The fair cross-tokenizer metric: bits/byte

Val loss across different tokenizers is **not directly comparable**
(tokens of different lengths). Universal unit: bits per byte =
`loss ÷ ln2 ÷ bytes_per_token` (loss is in nats).

B1's intermediate checkpoints, measured under the same protocol
(eval.py, 32 batches):

| Model | Steps | Val loss | bits/byte |
|---|---|---|---|
| B1 old vocab | 50k | 3.694 | 1.317 |
| B1 old vocab | 100k | 3.561 | 1.268 |
| B1 old vocab | 80k (interpolated) | ≈3.61 | 1.287 |
| **ExpC new vocab** | **80k (final)** | **3.447** | **1.086** |
| B1 old vocab | 287k (final) | 3.039 | 1.083 |

Two conclusions:

1. **At the same 80k steps**: 1.287 → 1.086 bits/byte, **15.6% fewer
   bits per byte** — pure tokenizer win
2. **At the same final quality**: ExpC with 80k steps (655M tokens)
   matched B1's 287k steps (2.35B tokens) on bits/byte (1.086 vs
   1.083) — **1/3.6 of the compute**

```bash
IDS_FILE=data/train.txt.ids32k N_LAYER=12 N_EMBD=768 N_HEAD=12 \
BATCH_TOKENS=8192 MICRO_BATCH=2048 LR=2e-3 STEPS=80000 \
WARMUP=2000 VAL_EVERY=5000 SAVE_EVERY=20000 \
python  -m wren.train data/train.txt data/bpe_32k.json ckpt_expC data/val.txt
```

Actual wall time: 587 minutes (9.8 hours, 18.7K tok/s), with a
checkpoint every 20k steps.

## Lessons of this stage

- **a vocabulary grows out of its corpus**: the corpus's character
  diversity directly consumes vocabulary budget — 0.001% contamination
  showed up in 36% of the vocabulary
- **byte-level fallback is free insurance**: a 256-byte alphabet makes
  the concept of unk disappear, roundtrips are exact — every modern LLM
  since GPT-2 chose this path
- **switching tokenizers means switching units**: bits/byte is the
  lingua franca across vocabularies