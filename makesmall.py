# 阶段1: 在任意文本上训练 BPE 分词器
# 原理: BPE = 从字符开始, 反复合并语料中最相邻的 token 对, 直到达到 vocab_size
#       高频组合(如 "the")会变成单个 token, 低频词被拆成碎片 → 小词表也能覆盖任意文本
import sys
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import Whitespace

def build(text_file, out_file, vocab_size=4096):
    tok = Tokenizer(BPE(unk_token="[UNK]"))
    tok.pre_tokenizer = Whitespace()
    trainer = BpeTrainer(vocab_size=vocab_size, min_frequency=2,
                         special_tokens=["<|endoftext|>"])
    tok.train(files=[text_file], trainer=trainer)
    tok.save(out_file)
    print(f"vocab={tok.get_vocab_size()}")

if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 4096)