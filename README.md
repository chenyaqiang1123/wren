# wren 🐦

**English** | [简体中文](README.zh-CN.md)

> **A tiny language model, trained end-to-end on one Mac — every step
> from first principles.**
>
> The wren is the smallest songbird in North America, barely half a
> sparrow's weight — yet it sings 150+ song types, in the same family as
> the thrush. This language model is the same: small in parameters,
> complete in pipeline — data, tokenizer, pretraining, evaluation, SFT,
> LoRA, quantization, deployment. **Not one stage missing.**

A 48GB Mac, from zero, trains a small language model **completely**:
corpus download → cleaning & dedup → BPE tokenizer training →
pretraining → evaluation → SFT → LoRA → quantization → KV-cache
streaming server → chat-client integration → byte-level tokenizer
rebirth.

Nothing is a black box: every step is explained from first principles,
and every decision is backed by a controlled experiment.

## The final form

A **110M-parameter** decoder-only model, SFT'd into a local streaming
chat assistant, served over an OpenAI-compatible SSE endpoint and
plugged into a chat client — sampling, KV-cache, detokenizer and HTTP
server all hand-written with the standard library.

## Scoreboard

### Pretraining (32M-token validation set; lower val loss is better)

| Experiment | Params | Tokens | Val loss | Notes |
|---|---|---|---|---|
| baseline | 23.2M | 150M | 3.421 | first smoke run |
| B-fast | 54.5M | 150M | 3.360 | wider & deeper |
| ExpA | 23.2M | 2.53B | 3.288 | data scaling: 2B+ tokens |
| **B1** | **110M** | **2.35B** | **3.039** | final pretrained model |
| **ExpC** | 110M | 0.66B | 3.447 | **byte-level 32K vocab**: 0.753 bits/byte — ties B1 with 1/3.6 the compute |

### SFT / LoRA (same validation set)

| Method | Trainable | Val loss | Time |
|---|---|---|---|
| full SFT | 110M (100%) | 2.692 | 10.8 min |
| **LoRA** | **1.18M (1.06%)** | **2.687** | **6.8 min** |

LoRA ties full fine-tuning with 1% of the trainable parameters.

### Quantization (MLX `nn.quantize`, group_size 64)

| Precision | Size | Val loss | Cost |
|---|---|---|---|
| fp32 | 441 MB | 2.6908 | — |
| 8-bit | 124 MB | 2.6904 | ≈0 |
| 4-bit | 69 MB | 2.7112 | +0.02, size ÷6.4 |

### Tokenizer (10MB corpus, measured)

| | Old bpe_16k | New bpe_32k (byte-level) |
|---|---|---|
| compression | 4.03 chars/tok | **4.56 chars/tok** (−11.5%) |
| spaces | silently dropped at encode time | `Ġ`, first-class citizens |
| unknown chars | `unk`, irreversible | 256-byte fallback, exact roundtrip |
| model val bits/byte | 0.751 (287k steps) | **0.753 (80k steps, 1/3.6 compute)** |

## Pipeline at a glance

```
FineWeb-Edu (parquet shards)
   │  clean_data.py     edu_score≥2.5, length filter, line-repeat/garble, MinHash+LSH dedup
   │  merge_dedup.py    global SHA1 exact dedup, \n\n\n document separator
   ▼
train.txt 3.1GB / train_A.txt 9.5GB  (clean English corpus)
   │
   ├─ build BPE 16K ────────────┐
   ▼                            ▼
minigpt.py + train.py ──► ckpt_expB (110M, 2.35B tokens, val 3.039)
   │                            │
   │  eval.py                   │  prepare_sft_data.py (Dolly-15k, chat template)
   │                            ▼
   │                     sft.py / lora.py ──► ckpt_sft / ckpt_lora
   │                            │
   │  quantize_demo.py          │  chat_server.py (KV-cache + SSE + detok DP)
   ▼                            ▼
ckpt_sft_q4 (69MB)        launchd daemon :8012 ──► dsh chat client
```

## Chapters

| Ch. | Content | Scripts |
|---|---|---|
| [01 Data](docs/01-data.md) | FineWeb-Edu download, cleaning, two-level dedup | `clean_data.py` `merge_dedup.py` |
| [02 Tokenizer](docs/02-tokenizer.md) | BPE from scratch, the 16K vocab, its autopsy | `build_bpe32.py` |
| [03 Pretraining](docs/03-pretrain.md) | MiniGPT architecture, training loop, scaling experiments | `minigpt.py` `train.py` |
| [04 Evaluation](docs/04-eval.md) | val loss, probes, cross-experiment controls | `eval.py` `generate.py` |
| [05 SFT](docs/05-sft.md) | chat template, loss masking, Dolly-15k | `prepare_sft_data.py` `sft.py` |
| [06 LoRA](docs/06-lora.md) | low-rank adaptation; 1.06% ties full fine-tuning | `lora.py` |
| [07 Inference](docs/07-inference.md) | quantization, KV-cache, streaming detok, SSE server | `quantize_demo.py` `kvcache.py` `chat_server.py` |
| [08 Byte-level BPE](docs/08-byte-bpe.md) | vocabulary contamination, the GPT-2 recipe, retrain experiment | `build_bpe32.py` |

中文版见 [docs/zh/](docs/zh/)。

## Quick start

```bash
# Environment: Apple Silicon Mac, Python 3.11+
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt

# 1. Data (needs ~45GB disk; parquet shards from HF)
.venv/bin/python download_shards.py
.venv/bin/python clean_data.py            # parquet → clean_*.txt
.venv/bin/python merge_dedup.py data/train_A.txt data/clean_2016.txt data/clean_2022.txt

# 2. Tokenizer + pretraining
.venv/bin/python train.py data/train_A.txt data/bpe_16k.json ckpt_expB data/val.txt
#    env knobs: N_LAYER=12 N_EMBD=768 N_HEAD=12 STEPS=287000 BATCH_TOKENS=8192 ...

# 3. Evaluation
.venv/bin/python eval.py ckpt_expB data/bpe_16k.json data/val.txt

# 4. SFT (Dolly-15k) + LoRA
.venv/bin/python prepare_sft_data.py
.venv/bin/python sft.py  data/sft_train.npy ckpt_sft
.venv/bin/python lora.py data/sft_train.npy ckpt_lora

# 5. Chat server (OpenAI-compatible SSE, :8012)
.venv/bin/python chat_server.py ckpt_sft 8012
curl http://127.0.0.1:8012/v1/chat/completions \
  -d '{"model":"minigpt-sft","messages":[{"role":"user","content":"What is a taco?"}],"stream":true}'
```

## Hardware & engineering notes

- **Single Metal device**: 48GB unified memory. 110M model +
  BATCH_TOKENS=8192 activations ≈ 13GB; overlaid with resident services,
  use `MICRO_BATCH=2048` gradient accumulation — mathematically
  equivalent, half the memory.
- **2.5B-token id stream (~10GB)** never fits in memory: encode to int32
  binary in a stream, train through `np.memmap` random-offset windows —
  resident memory is independent of corpus size.
- Training throughput reference: a 110M model on M4-Max-class hardware
  runs ~21K tok/s; 2.35B tokens in ~30 hours.
- Random-offset sampling uses a numpy int64 RNG — past 2.1B tokens
  `mx.random.randint` silently overflows and returns 0.

## References

- Overall route: [luka0x12/Lyra](https://github.com/luka0x12/Lyra)
  (326M-parameter end-to-end walkthrough)
- [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) corpus
- [Dolly-15k](https://github.com/databrickslabs/dolly) SFT data

## License

MIT