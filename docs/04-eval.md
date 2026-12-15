# 04 Evaluation: val loss, probes and controls

> Scripts: `wren/eval.py` `wren/generate.py`
>
> 🌐 English | [简体中文](zh/04-eval.md)

Evaluation in three layers, hard to soft:

## A. Validation perplexity (val loss / ppl)

The most objective language-modeling metric. `val.txt` is 32M characters
that never entered training:

```python
def val_ppl(model, tok, val_file, max_batches=32, block=512):
    # random windows, no_grad forward, mean cross_entropy
```

- **ppl = exp(loss)**: on average, how many parts of the vocabulary the
  model is torn between
- ppl=1 → fully certain; ppl=vocab → knows nothing (random)
- compare against the training curve: train keeps dropping while val
  rebounds = overfitting

**The cross-tokenizer trap**: different tokenizers have different loss
units (tokens of different lengths)! The universal metric is
**bits/byte = loss ÷ ln2 ÷ bytes_per_token** (loss is in nats; eval.py does
the ln2 conversion — an earlier version of this table skipped it and reported
nats/byte under the bits/byte label; ×1.4427 fixes the numbers, ranking unchanged):

| Model | Val loss | bytes/tok | bits/byte |
|---|---|---|---|
| B1 old vocab, 287k steps | 3.039 | 4.048 | 1.083 |
| B1 @ step 100k | 3.561 | 4.048 | 1.268 |
| B1 @ step 50k | 3.694 | 4.048 | 1.317 |

This table is the control group for the retrain experiment in
[08](08-byte-bpe.md).

## B. Fixed-prompt probes

Hand-designed probes covering common sense / arithmetic / code / literature:

```
'Once upon a time,'      → did it learn narrative voice?
'17 * 23 ='              → is arithmetic memorized or computed?
'def fibonacci'          → code structure?
```

The value of probes is not the score but **what got learned first and
what didn't** — it directly guides data mixing. For example, the
arithmetic probe "looks learned" at 50k steps (the output *format* is
right), but change the numbers and it fails — it learned digit
co-occurrence statistics, not the algorithm.

## C. Cross-checkpoint comparison

The same prompt side by side across checkpoints, watching the evolution:

```
baseline 150M:  'Once upon a time, the history of...'      (web-parroting)
B1 2.35B:       'Once upon a time, the launch of the...'   (narrative structure)
after SFT:      it answers questions instead of continuing text
```

## Evaluation discipline

- **val only ever enters eval, never training** (when train_A grew to
  9.5GB for data scaling, val.txt was carved separately)
- intermediate checkpoints must be individually evaluable:
  `eval.py ckpt_expB/step_0050000 ...`
- when a loss looks suspiciously good, suspect evaluation leakage first,
  then celebrate