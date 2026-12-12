# 03 Pretraining: the MiniGPT Architecture and Training Loop

> Scripts: `wren/minigpt.py` (model) `wren/train.py` (training loop)
> Artifact: `ckpt_expB/` — 110M params, 2.35B tokens, val loss 3.039
>
> 🌐 English | [简体中文](zh/03-pretrain.md)

## The model: a decoder-only Transformer

`wren/minigpt.py` is ~200 lines, a textbook GPT-family decoder:

```
x (B,T) → token embedding + positional info via RoPE (inside attention)
  → [RMSNorm → causal self-attention → +residual
     RMSNorm → MLP(4× expand → gated activation → project back) → +residual] × n_layer
  → RMSNorm → LM head (T,V)
```

Why each component exists:

| Component | Replaces | Why |
|---|---|---|
| **causal mask** | — | position t sees only ≤ t; one forward pass trains every position's next-token prediction without cheating |
| **RoPE** | learned position embeddings | positions become rotation angles; extrapolates to longer contexts without collapse |
| **RMSNorm** (pre-norm) | LayerNorm | simpler (no mean subtraction); pre-norm keeps a clean residual highway, stabilizing deep stacks |
| **gated MLP** | plain FFN | SwiGLU-style; more expressiveness per parameter |
| **cross-entropy** | — | softmax over the vocabulary at every position, penalizing probability mass off the true next token |

The objective in one sentence: **an infinite fill-in-the-blank** — dig a
random 512-token window, shift right by one for labels, and guess the next
token out of 16384 candidates.

## The training loop: one complete step

```
fetch batch (random offsets, dig windows) → forward for loss
→ backward for gradients → clip (L2 norm > 1 rescale) → AdamW update → zero
```

Hyperparameter intuition (all in `wren/train.py` comments):

- **lr**: step size; warmup ramps from 0 over a few hundred steps so the
  initial gradients don't wreck the weights; cosine decay to 10% of peak
  for fine-tuning convergence
- **weight_decay 0.1**: penalizes large weights; regularization
- **BATCH_TOKENS 8192**: gradient averaged over 8192 tokens per step

## Three engineering points that decided success

### 1. Streaming encoding to disk

9.5GB of corpus → 2.35B tokens; ids as int32 = **10GB** — never in memory
(the first version held one `mx.array` and pinned Metal wired memory at
31GB; the system swapped and training froze at step 50). Now:

```python
# encode: per-line encode_batch, appended straight to a binary file
ids.tofile(fout)
# train: memmap; the OS pages in from SSD/page cache on demand
arr = np.memmap(ids_path, dtype=np.int32, mode="r")
offsets = rng_np.integers(0, len(arr) - seq_len, (mb,))
```

Resident memory is independent of corpus size; restarting training
never re-encodes.

### 2. Gradient accumulation to save activation memory

110M model @ 8192 tokens/step needs ~13GB of activations; stacked with
resident services it filled all 48GB → Metal throttled training to a
crawl. `MICRO_BATCH=2048` splits each step into 4 micro-batches,
forwarded and back-propagated one at a time with gradients accumulated —
**the mean of means equals the overall mean**: mathematically identical,
half the memory.

### 3. int64 offset sampling

2.35B tokens exceeds MLX's int32 limit, and `mx.random.randint`
**silently overflows and returns 0** (every batch digs from the start!).
Switched to a numpy int64 RNG. A silent-overflow bug raises no error and
produces no NaN — the loss curve just looks *suspiciously good*.

## The scaling ladder

| Experiment | Params | Tokens | Val loss | What it proved |
|---|---|---|---|---|
| baseline | 23.2M | 150M | 3.421 | the pipeline works |
| B-fast | 54.5M | 150M | 3.360 | wider/deeper helps |
| ExpA | 23.2M | 2.53B | 3.288 | **data scaling**: same model ×17 tokens |
| **B1** | **110M** | **2.35B** | **3.039** | scale both model and data |

B1 config: `N_LAYER=12 N_EMBD=768 N_HEAD=12`, LR 2e-3 cosine, 287k steps
× 8192 = 2.35B tokens, 21K tok/s, ~30 hours.

## What you watch during training

- **train loss curve**: smooth descent = healthy; spikes = lr too high /
  bad batch
- **val loss**: data the training never saw; train down + val up =
  overfitting signal
- **ppl = exp(loss)**: "on average, how many parts of the vocabulary is
  the model torn between" — random guessing = 16384
- one line every 50 steps, a validation every 5k, a checkpoint every 20k
  (crash insurance for long runs)