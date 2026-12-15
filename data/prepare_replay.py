# SFT 防遗忘 replay 混合 (2026-12 上限系列 Phase 3)
# sft.py 不用改: 直接把 replay 样本混进 sft_train.npy, mask 全 1 (整窗都算 loss = LM 式训练)。
#
# 跑法:
#   .venv/bin/python data/prepare_replay.py data/sft32k data/train_A.txt.ids32k data/sft32k_replay [frac]
#     frac = replay token 数 / sft token 数, 默认 0.25
#
# 输出 out_dir/: sft_train.npy / sft_train_mask.npy (混合后) + sft_val*.npy (原样拷)
import os, sys
import numpy as np

sft_dir = sys.argv[1]                    # sft_train.npy / sft_train_mask.npy / sft_val*.npy
corpus_ids = sys.argv[2]                 # 预训练 ids 原始 memmap (int32, 无 header)
out_dir = sys.argv[3] if len(sys.argv) > 3 else sft_dir + "_replay"
frac = float(sys.argv[4]) if len(sys.argv) > 4 else 0.25
block = 512

toks = np.load(os.path.join(sft_dir, "sft_train.npy"), mmap_mode="r")
mask = np.load(os.path.join(sft_dir, "sft_train_mask.npy"), mmap_mode="r")
corpus = np.memmap(corpus_ids, dtype=np.int32, mode="r")
print(f"sft: {len(toks)} toks   corpus: {len(corpus)} toks   replay_frac={frac}")

# replay 窗数: 按 token 数换算成整窗 (513 tok/窗, 与 sft.py 采样口径一致)
n_sft = len(toks)
# replay token 数: sft 是平铺 token 流 (训练时再切窗), mask 全 1 = LM 式整段计损
n_replay = int(frac * n_sft)
rng = np.random.default_rng(1337)        # 固定种子: 混合可复现
seg = 513                                # 随机段拼接, 段间无重叠
n_seg = n_replay // seg + 1
starts = rng.integers(0, len(corpus) - seg - 2, (n_seg,))
replay = np.concatenate([np.asarray(corpus[o:o + seg]) for o in starts]).astype(np.int32)[:n_replay]
replay_mask = np.ones(n_replay, dtype=np.uint8)

mixed = np.concatenate([np.asarray(toks), replay], axis=0)
mixed_mask = np.concatenate([np.asarray(mask), replay_mask], axis=0)

os.makedirs(out_dir, exist_ok=True)
np.save(os.path.join(out_dir, "sft_train.npy"), mixed)
np.save(os.path.join(out_dir, "sft_train_mask.npy"), mixed_mask)
for f in ("sft_val.npy", "sft_val_mask.npy"):
    src = os.path.join(sft_dir, f)
    if os.path.exists(src):
        np.save(os.path.join(out_dir, f), np.load(src, mmap_mode="r"))
resp = int(mixed_mask.astype(np.int64).sum())
print(f"混合完成: {len(mixed)} toks (sft {n_sft} + replay {n_replay}), "
      f"计损 tokens {resp} ({100*resp/len(mixed):.0f}%), -> {out_dir}")