# 阶段5: SFT 数据准备 —— 本阶段唯一的核心新概念就在这里: loss masking
#
# 【原理】预训练: 每个 token 都是监督目标 (预测下一个 token)。
#          SFT:   prompt(指令)是"条件"不是"目标"——只对 response 部分算 loss。
#          如果不 mask: (1) 模型浪费容量学"复述问题" (2) 学会自问自答、角色混乱
#          (3) 生成时永远停不下来 (没人教它 </s> 是终点)
#
# 【格式】Alpaca 风格纯文本模板 (我们的 BPE 没有 chat 特殊 token, 用文本标记即可):
#          ### Instruction:\n{instruction}\n\n### Response:\n{response}</s>
#          context 列非空时并入 instruction (Dolly 标准做法)。
#          </s> (id=0, special token) 作为每条样本的结尾 —— 教模型"何时闭嘴"。
#
# 【打包】所有样本首尾相接成一条流, 配一个平行的 mask 流 (0=指令区, 1=回答区)。
#          训练时和预训练完全一样地挖 512 窗口, 只是 loss 逐位置乘 mask 再求均值:
#             loss = Σ CE_i·mask_i / Σ mask_i
#          样本可以横跨窗口边界 —— mask 跟着 token 走, 永远对齐。
#
# 输出: data/sft_train.npy (int32 tokens) + sft_train_mask.npy (uint8 0/1)
#       data/sft_val.npy / sft_val_mask.npy (500 条留做验证, 训练永不接触)
import os
import numpy as np
from datasets import load_dataset
from tokenizers import Tokenizer

SEED = 1337
OUT = os.environ.get("SFT_OUT", "data")
TOK_FILE = os.environ.get("TOK_FILE", "data/bpe_16k.json")

def main():
    tok = Tokenizer.from_file(TOK_FILE)
    # id=0 在 16k 词表中 decode 为 ''(隐形 token); 在字节级 32k 词表中是 '\x00'(NUL 字节,
    # 显示同样不可见, 且模型照常收到梯度)。两者都是完美的 EOS: 独立 id、不可见、可训练。
    # 不改词表(保持与预训练可比), SFT 时给 id 0 的梯度教会模型"何时闭嘴"。
    eos_id = 0
    assert tok.decode([eos_id]) in ("", "\x00") and eos_id < tok.get_vocab_size()
    print(f"tokenizer: {TOK_FILE} (vocab {tok.get_vocab_size()})")
    print(f"EOS token id = {eos_id} (decode={tok.decode([eos_id])!r})")
    ds = load_dataset("databricks/databricks-dolly-15k")["train"]

    # 过滤: 空 response / 空 instruction 的脏样本
    rows = [r for r in ds if r["response"].strip() and (r["instruction"].strip() or r["context"].strip())]
    print(f"过滤后样本: {len(rows)} / {len(ds)}")

    rng = np.random.default_rng(SEED)
    perm = rng.permutation(len(rows))
    n_val = 500
    val_idx, train_idx = perm[:n_val], perm[n_val:]

    def build_example(r):
        """返回 (prompt_tokens, response_tokens)。prompt 不计 loss, response+EOS 计 loss。"""
        instr = r["instruction"].strip()
        ctx = (r["context"] or "").strip()
        if ctx:
            instr = f"{ctx}\n\n{instr}" if instr else ctx
        prompt_text = f"### Instruction:\n{instr}\n\n### Response:\n"
        p = tok.encode(prompt_text).ids          # prompt: mask=0
        resp = tok.encode(r["response"].strip()).ids  # response: mask=1
        return p, resp + [eos_id]                # EOS 也算 response 的一部分(要学!)

    def pack(idxs):
        toks, masks = [], []
        lens_p, lens_r = [], []
        for i in idxs:
            p, r = build_example(rows[int(i)])
            lens_p.append(len(p)); lens_r.append(len(r))
            toks += p;   masks += [0] * len(p)
            toks += r;   masks += [1] * len(r)
        return (np.array(toks, dtype=np.int32), np.array(masks, dtype=np.uint8),
                np.array(lens_p), np.array(lens_r))

    t_toks, t_mask, lp, lr_ = pack(train_idx)
    v_toks, v_mask, lvp, lvr = pack(val_idx)

    os.makedirs(OUT, exist_ok=True)   # SFT_OUT 指到不存在的目录 (如 data/sft32k) 时 np.save 直接 FileNotFoundError
    np.save(f"{OUT}/sft_train.npy", t_toks)
    np.save(f"{OUT}/sft_train_mask.npy", t_mask)
    np.save(f"{OUT}/sft_val.npy", v_toks)
    np.save(f"{OUT}/sft_val_mask.npy", v_mask)

    # ── 统计报告 ──
    def stats(name, toks, mask, p_lens, r_lens):
        sup = int(mask.sum())
        print(f"\n[{name}] 样本流 {len(toks)/1e6:.2f}M tokens")
        print(f"  prompt 长度: 均值 {p_lens.mean():.0f} / 中位 {np.median(p_lens):.0f} / 最大 {p_lens.max()}")
        print(f"  response 长度: 均值 {r_lens.mean():.0f} / 中位 {np.median(r_lens):.0f} / 最大 {r_lens.max()}")
        print(f"  监督位置(mask=1): {sup/1e6:.2f}M tokens = {sup/len(toks)*100:.0f}% (其余是 prompt, 不产生梯度)")
        print(f"  每 epoch token 数 ≈ {len(toks)/1e6:.2f}M → 8192 batch 下 ≈ {len(toks)//8192} 步/epoch")
    stats("train", t_toks, t_mask, lp, lr_)
    stats("val(500条)", v_toks, v_mask, lvp, lvr)

    # ── 肉眼检查一条: mask 的两种颜色 ──
    r = rows[int(train_idx[0])]
    p, resp = build_example(r)
    print(f"\n── 样本示例 (instruction={r['category']!r}):")
    print(f"  prompt 区 (mask=0, {len(p)} tok): {tok.decode(p[:20])}...")
    print(f"  resp  区 (mask=1, {len(resp)} tok): {tok.decode(resp[:20])}...")
    # 编码边界检查: 分开编码 prompt+response 再拼接, 与整体编码应一致 (BPE 无跨边界合并时)
    full = tok.encode(f"### Instruction:\n{r['instruction'].strip()}\n\n### Response:\n{r['response'].strip()}\n").ids + [eos_id]
    joint = p + resp
    same = full == joint
    print(f"  编码边界检查 (分开编码拼接 == 整体编码?): {same}  ({len(full)} vs {len(joint)} tok)")

if __name__ == "__main__":
    main()
