# 阶段7: 字节级 BPE (GPT-2 方案) —— 词表 32K
# 与旧 bpe_16k.json 的三个本质区别:
#   1. pre_tokenizer = ByteLevel: 文本先按 GPT-2 正则切成段, 每段变成字节序列,
#      空格 → 'Ġ' 标记 —— 空格成为一等公民, 不再被静默丢弃
#   2. initial_alphabet = 全部 256 个字节字符 → 任何字符(汉字/emoji/坏字节)
#      都有兜底表示, 永不 OOV, 也不会再"撑爆字母表"
#   3. decoder = ByteLevel: 编码可逆, decode(encode(x)) == x 精确还原
# 注意 API: 配置好的 BpeTrainer 要经 trainer.train(files) 产出 tokenizer,
#          Tokenizer.train(files) 会另起一个 vocab_size=30000 的默认 trainer (坑)
import time
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

t0 = time.time()
tok = Tokenizer(models.BPE())
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
trainer = trainers.BpeTrainer(
    vocab_size=32000,
    min_frequency=2,
    initial_alphabet=[chr(b) for b in range(256)],  # 256 字节字符打满兜底
    show_progress=True,
)
tok.train(["data/bpe_corpus.txt"], trainer=trainer)
tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
tok.decoder = decoders.ByteLevel()
tok.save("data/bpe_32k.json")
print(f"done in {time.time()-t0:.0f}s, vocab={tok.get_vocab_size()}")
