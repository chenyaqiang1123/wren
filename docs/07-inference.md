# 07 Inference & Deployment: Quantization, KV-cache, Streaming Detok, SSE Server

> Scripts: `wren/quantize_demo.py` `wren/kvcache.py` `wren/chat_server.py` `wren/data/build_wordfreq.py`
> Deployment: launchd on `:8012`, OpenAI-compatible API serving a chat client
>
> 🌐 English | [简体中文](zh/07-inference.md)

Training only produces weights. This stage turns the 110M model into a
**chattable service**: sampling, KV-cache, a streaming detokenizer and
HTTP/SSE — all hand-written.

## Quantization: MLX `nn.quantize`

Squeeze fp32 weights into 4/8-bit integers with per-group scale and
zero-point:

| Precision | Size | Val loss | Cost |
|---|---|---|---|
| fp32 | 441 MB | 2.6908 | — |
| 8-bit | 124 MB | 2.6904 | ≈0 |
| 4-bit | 69 MB | 2.7112 | +0.02, size ÷6.4 |

```python
def quantize(model, bits=4, group_size=64):
    # group_size=64: one scale/zero-point per 64 weights
```

In one line: weight dynamic range is narrow within a group of 64, so
intra-group quantization error is small; smaller group_size = more
accurate but bigger. The +0.02 loss at 4-bit is practically free.

## KV-cache: the heart of incremental decoding

Autoregressive generation produces one new token per step, but the naive
approach recomputes attention over the whole sequence every step — O(T²)
repeated work. The observation:

- old tokens' **K, V vectors never change** when new tokens arrive
  (causality)
- → cache K/V per layer; each new token computes only its own q/k/v and
  concatenates with the cache

```python
# per-layer caches: k_cache[l], v_cache[l]
# new token: q = W_q(x) (1 position), K/V concatenated with cache
# note: incremental decode has no causal mask (one q row, all visible)
# note: RoPE uses rope_offset = cache length; positions must not restart at 0
```

Measured over 200 generated tokens: without cache, every step
recomputes the full sequence; with cache, one position per step.

## The streaming server: chat_server.py (stdlib only)

```
http.server.HTTPServer → /v1/chat/completions (SSE)
    build_prompt: messages → chat template → one forward for token #1
    sampling: temperature + top-k (k=40)
    loop: KV-cache increment → detok → sentence accumulation → yield "data: {...}\n\n"
    EOS 0 or max_tokens(256, client-tunable) → "data: [DONE]"
```

Resident under launchd (`com.minigpt.chatserver`); on the client side,
`cordis.patch.yml` registers `minigpt-local` as a provider — the tiny
model plugs into a chat client as a fully OpenAI-compatible backend.

## The biggest trap: the streaming detokenizer

Old vocab dropped spaces + HF batch decode blindly re-inserted them →
streaming output shattered into `'Con tain er'`. The fix (all inside
`wren/chat_server.py`):

### Word-frequency language model + dynamic programming

`wren/data/build_wordfreq.py` scans 400MB of training corpus → a Counter of 400k
frequent words (1.65B instances). The decoder takes a run of pieces and
DPs for the **optimal segmentation**: adjacent pieces that form a
frequent word → glue; that are word fragments → keep apart; OOV outside
the lexicon → separate with spaces.

### Five gates (against bad glues)

In streaming, pieces arrive one at a time; decisions must stay
conservative:

1. **function-word protection**: 25 words (`the/a/is`…) stay atomic,
   never glued left or right
2. **FREQ membership**: a glue may only happen if the result is in the
   word-frequency table
3. **number rules**: `1 6384` fragments have a dedicated path
4. **JOIN_K=6**: at most 6 future pieces inspected before deciding the
   current seam
5. **punctuation glues left only** + opening-bracket exception
   (`( 1st` handling)

### Three operational facts

- launchd owns the process:
  `launchctl kickstart -k gui/$(id -u)/com.minigpt.chatserver`
- max_tokens is client-tunable: `"max_tokens": 4096` works directly
- a unit-test harness splices the detok function out of chat_server.py
  and runs it standalone: 12 cases + e2e check on
  `'1. Taco is a brick, 240 cm ( 7" )...'`

## Lessons of this stage

- **detok is the most underestimated part of the inference stack**:
  nobody watches it during training; everyone sees it on day one
- **silent errors cost the most**: int32 overflow, batch-decode space
  insertion — neither raises an error, both just make output ugly
- patching a sick tokenizer buys time; **curing** it means a new
  vocabulary (chapter 08) — but the detok surgery let the old vocabulary
  survive long enough to prove the point
## Epilogue: the byte-level era retires the scalpel

The bpe_32k vocabulary from stage 08 is GPT-2-style byte-level: token
strings carry **raw bytes** as Unicode chars (`Ġ` = space, `ð` = 0xF0).
Neither premise of the old detok survives:

- Spaces are never lost (`Ġ` *is* the space) → the wordfreq DP has nothing to fix
- But a new trap appears: `tok.decoder.decode()` reassembles token strings
  as UTF-8, and a **split multi-byte character silently becomes U+FFFD** —
  bytes lost without an error

The fix (see `chat_server.py`), in two moves:

1. **`piece_to_bytes`**: invert GPT-2's `bytes_to_unicode` map, token id →
   the real bytes it stands for, bypassing the decoder entirely — lossless
2. **`ByteStreamDetok`**: Python's stdlib incremental UTF-8 decoder holds a
   partial character internally until the next piece arrives, flush() to
   finish — 40 lines replacing 300 lines of DP surgery

Routing is automatic by vocab size (`DETOK=auto|bytes|wordfreq`); the 16k
vocab still goes through the scalpel.

One quirk worth knowing: the first 256 vocab entries were built with bare
`chr(b)`, which disagrees with `bytes_to_unicode` for 96 non-printable
bytes (tab, control chars) — their single-byte tokens are unreachable in
the vocab and get dropped at encode time. Negligible on web text, but it
exists, and now it's written down.
