# 05 SFT: From Completion Machine to Chat Assistant

> Scripts: `wren/data/prepare_sft_data.py` `wren/sft.py`
> Data: [Dolly-15k](https://github.com/databrickslabs/dolly), human-written instructions
> Artifact: `ckpt_sft/` val loss 2.692
>
> 🌐 English | [简体中文](zh/05-sft.md)

## What the pretrained model lacks

B1 learned the statistical laws of the entire English internet — it
**continues** everything but doesn't **answer**:

```
'### Instruction:\nWhat is a taco?\n\n### Response:\nA taco is a Mexican
 food. Another taco is...'   ← it starts listing more taco entries
```

The missing piece isn't knowledge, it's **conditioning of behavior**:
making next-token prediction converge on "answer" instead of "continue"
when the context is an instruction. SFT teaches exactly that behavior.

## Chat template: a grammar for dialogue

```
### Instruction:
{user}

### Response:
{assistant}

```

Every training sample is assembled into this format; the model learns
"what comes after `### Response:`". At inference the same assembly —
**the template is the protocol**, and both sides must match
character-for-character.

## Loss masking: learn the answer, not the question

In a sample, the model has already *seen* the question part (it is the
condition, not the target). Without masking, the model would spend
capacity learning "how to assemble a question" — while questions are
sampled from a fixed distribution, carrying no information:

```python
loss_i = cross_entropy(logits[t-1], ids[t]) * mask[t]
# mask: 0 on the question span, 1 on the response span
# mean over masked tokens only (not over the full length!)
```

## Data pipeline: prepare_sft_data.py

```
dolly_triples.json (15k examples, 11 task categories)
  → assemble chat template
  → bpe_16k tokenize, recording the mask in parallel
  → sft_train.npy + sft_train_mask.npy   (int32 ids + 0/1 mask)
  → 95/5 train/val split
```

Result: `sft_train` 3.19M tokens / `sft_val` 94.8K tokens.

## Training: sft.py

Isomorphic to pretraining, with three differences:

1. **Data**: no memmap random windows — **whole samples** fed in order
   (samples have natural boundaries)
2. **Loss**: weighted cross-entropy (see above)
3. **lr**: 2e-3 → **6e-4**, only ~3 epochs — 1700× less data, and a large
   lr would wash away the pretrained weights

```bash
.venv/bin/python  -m wren.sft data/sft_train.npy ckpt_sft
# val 2.692 vs pretrain 3.039; trained in 10.8 minutes
```

## Why 2.69 < 3.04 is not a contradiction

SFT val loss is computed **only on response spans** (questions are
masked), and dialogue text has lower entropy anyway — these are scores on
different exams, comparable only vertically (same exam before/after SFT),
never horizontally. The real capability jump shows in the probes: B1 only
continued text; after SFT it answers questions.

## A side-effect warning

SFT data is 15k examples / 3.19M tokens — **less than 0.15% of
pretraining**. 110M parameters over 3 epochs on this risks a narrow
generalization boundary: ask something outside the template (a long
conversation without Response turns) and behavior drifts. This motivates
both chapter 06's LoRA and the "expand data to 50–100K" backlog item.
## Epilogue: the same recipe on the 32k vocabulary

After stage 08 retrained the tokenizer, Dolly was re-encoded with
`bpe_32k.json` (`TOK_FILE` + `SFT_OUT` env vars, output in `data/sft32k/`)
and fine-tuned from `ckpt_expC`:

| | full SFT | LoRA r=8 |
|---|---|---|
| val CE | 3.0435 | **3.0403** |
| bits/byte | 0.965 | 0.964 |
| wall time | 18.9 min | 7.7 min |

The 32k-vocab CE is **not comparable** to the old 2.692 — different tokens
carry different information. Convert to bits/byte (÷ ln2 ÷ bytes/token on val):
old 4.05 → 0.959, new 4.51 → 0.965. The byte-level vocabulary costs
nothing at SFT, and eats the same Dolly in 2.81M tokens instead of 2.96M.
LoRA beat full fine-tuning for the third time — same script as the 16k era.
