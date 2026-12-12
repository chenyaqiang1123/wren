# 06 LoRA: 1.06% of the Parameters Ties Full Fine-tuning

> Script: `wren/lora.py`
> Artifact: `ckpt_lora/` — 1.180M trainable params, val loss 2.687
>
> 🌐 English | [简体中文](zh/06-lora.md)

## Principle: the low-rank increment

Full fine-tuning modifies every weight matrix W (d×k). LoRA's
observation: the *delta* ΔW needed for adaptation is low-rank — a task
only activates a small slice of the model's degrees of freedom:

```
W' = W + B @ A        B: d×r, A: r×k,  r=8
```

- W frozen (pretrained weights kept as-is)
- only A, B trained: parameters drop from d×k to r×(d+k)
- at train time: output = `W x + B(A x) * alpha/r`
- at inference B@A can be merged into W — **zero latency overhead**

Applied to the attention q/k/v/o projections.

## Measurement: 1.06% of parameters ties 100%

| Method | Trainable | Val loss | Time |
|---|---|---|---|
| full SFT | 110M (100%) | 2.692 | 10.8 min |
| **LoRA r=8** | **1.180M (1.06%)** | **2.687** | **6.8 min** |

LoRA is even marginally better (noise level) — for SFT, a task that
merely *nudges* the behavior distribution, the extra capacity of full
fine-tuning goes unused.

## Key hyperparameters

- **r (rank) = 8**: the rank of the low-rank factorization. Harder tasks
  want larger r; 8 suffices for chat SFT
- **alpha**: scaling of the increment; convention 2×r or r
- **lr**: same order as full fine-tuning (1e-3 scale) — A and B start
  from scratch, but their product starts at 0
- initialization: A random small, B all zeros → ΔW = 0 at step 0, the
  pretrained model is undisturbed

## MLX implementation notes (gotchas)

- parameter traversal via `mlx.utils.tree_flatten / tree_map` — the
  LoRA-wrapped model is nested dicts, not a flat list
- `take_along_axis` instead of boolean indexing (MLX 0.32 has no bool
  indexing)
- freezing = omitting from the optimizer's parameter list, plus
  `mx.stop_gradient(W)` on the forward pass to prune the gradient graph

## When to use LoRA

| Scenario | Choice |
|---|---|
| behavior change (instruction → chat) | LoRA suffices |
| injecting knowledge, new language, domain adaptation | full, or large r |
| multi-task / hot-swapping | LoRA (4.6MB increment per task) |
| latency-sensitive inference | either (merged = free) |