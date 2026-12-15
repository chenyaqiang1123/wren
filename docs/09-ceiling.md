# 09 The Ceiling Series: How 35M Params Closed the Gap to 110M

> Scripts: `wren/minigpt.py` (tied/qknorm/swiglu flags) `wren/train.py` `data/prepare_replay.py`
> Artifact: `ckpt_expE/` 35.3M params, 2.24B tokens, **1.0893 bits/byte**

## Question

ExpD (35.2M, d=384 L=6) sat at 1.1513 bpb on the val set; B1 (110M, d=768 L=12) had measured 1.083.
Of that 0.068 bpb gap, how much was **parameter count** and how much was **architecture and training recipe**?

Dissecting ExpD's 35.2M:

| Part | Params | Share |
|---|---|---|
| tok_emb + lm_head (untied, 32000×384 ×2) | 24.6M | **70%** |
| Transformer body | 10.6M | 30% |

The vocab ate 70% of the model. The series question: **within the same 35M budget, how close to the 110M waterline can we get?**

## Phase 0: Three Architecture Flags

Three kwargs in `minigpt.py`, all default-off (old checkpoints stay byte-identical):

| Flag | What it does | Buys |
|---|---|---|
| **tied** | lm_head reuses tok_emb weights; output is `x @ W.T` | 12.3M params freed (35%) |
| **swiglu** | `silu(fc(x)) * up(x)`, hidden 8d/3 to keep param count | Stronger MLP at equal params |
| **qknorm** | RMSNorm(head_dim) on Q/K, before RoPE | Keeps attention logits stable at high LR |

One constructor, `MiniGPT.from_cfg(cfg)`: missing keys → False → old arch. All four loaders (eval/sft/kvcache/chat_server) switched to it.

Two regression traps: after the MLP refactor the old arch silently computed `gelu(silu(z))` (eval jumped 1.1513→1.7993; caught by stashing and comparing against a fresh checkout); and an `mlx.nn.linear` submodule shadows the `nn.linear` function, so the tied output had to be a matmul. After the fix ExpD reproduces **1.1513 bit-exact**; 16 tests pass.

## Phase 1: The Probe Matrix (80M tok, 13020 steps)

Same shape A as the baseline, one variable at a time, cosine→10%, seed 1337:

| Probe | Config | bpb |
|---|---|---|
| P1 | d384 L6 H6, all flags, LR 2e-4 | 1.3870 |
| P2 | same, **LR 1e-3** | 1.2875 |
| P3 | d384 **L12** H6 @1e-3 | 1.2595 |
| **P4** | **d512 L6 H8** @1e-3 | **1.2589** |

P3/P4 tie (Δ0.0006) but P4 is 33% faster (62 vs 83 min) — width pays off first in short runs, depth rewards long ones. P4's shape goes to Phase 2.

**LR was the single biggest lever**: +0.10 bpb. nanoGPT used 6e-4 at 124M; ExpD had run flat 2e-4 with no anneal — the 35M model could take a much hotter learning rate. qknorm is what made 1e-3 survivable.

## Phase 2: ckpt_expE, Full Budget

d512 L6 H8 + three flags, 35.3M params, 2.24B tokens **one full epoch** = 364,599 steps, cosine→10%, 906 min (15.1h):

**1.0893 bpb** (loss 3.423, ppl 30.7)

| | Params | Tokens | bpb |
|---|---|---|---|
| B1 reference | 110M | 2.35B | 1.083 |
| ExpD | 35.2M | 1.68B | 1.1513 |
| **expE** | **35.3M** | **2.24B** | **1.0893** |

A 3.1× parameter gap, closed to **0.006 bpb**. The 12.3M freed by tying all went to the body; width + correct LR + a full epoch ate ~90% of the gap.

One bookkeeping trap: the real step size is **6144 tok/step**, not the nominal 8192 (micro_seqs = 2048//513 = 3 — each window keeps one token for the label). Counting steps at 7680 would have stopped at 0.8 epoch.

## Phase 3: SFT v2 With Replay

The replay-mix method, one command in `data/prepare_replay.py`, zero changes to sft.py:

Random 25% of pretraining tokens spliced onto the tail of sft_train.npy (701k tokens, fixed seed), mask all-1 (full-window LM loss); SFT rows keep response-only loss. The mix is 54% counted tokens:

| SFT | Base | Data | val.txt bpb |
|---|---|---|---|
| sft32k_expD | ExpD | 2.81M pure SFT | 1.332 |
| **sftE** | expE | 2.81M + 0.70M replay | **1.3122** |

The SFT run itself took 4.6 min (571 steps/epoch × 3). Replay doubles as anti-forgetting insurance: the floor on chat ability is pinned to the pretraining distribution.

## Verdict

| Source | Contribution (bpb) |
|---|---|
| Correct LR (2e-4→1e-3) + qknorm | ~0.10 (probe scale) |
| Width d384→d512 | ~0.03 (probe scale) |
| Tied + swiglu + full-epoch data | the rest of 1.1513→1.0893 |

The lesson: **for small models the first bottleneck is usually the recipe, not the parameter count**. 70% of the weights hanging on an untied output head, LR set at a fifth of what the model could take — fix the recipe first, then talk scale.

Serving: `com.minigpt.chatserver` now runs ckpt_sftE on :8012, OpenAI-compatible API.