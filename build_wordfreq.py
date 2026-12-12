# 构建 unigram 词频表 (给 chat_server 的词典 DP detokenizer 用)
# 为什么不用 /usr/share/dict/words: web2 是 23.6 万词的扁平集合, 没有频率 ——
#   con/tor/der/en 这些"碎片陷阱词"和真词等价, DP 平局时无法裁决 (Con|tain|er 粘不回 Container)。
# 语料自带的频率才是真信号: container 在文本里的出现次数 >> con → -log P 直接分开。
# 输出 data/wordfreq.pkl: {word: count} (只留 top-N) + total
import pickle, re, sys
from collections import Counter

SRC = sys.argv[1] if len(sys.argv) > 1 else "data/train_A.txt"
NBYTES = int(sys.argv[2]) if len(sys.argv) > 2 else 400_000_000
PAT = re.compile(r"[a-z]+")

cnt = Counter()
with open(SRC, "rb") as f:
    buf = b""
    while len(buf) < NBYTES:
        chunk = f.read(8 << 20)
        if not chunk:
            break
        buf += chunk
        text = buf.decode("utf-8", errors="ignore").lower()
        cnt.update(PAT.findall(text))
        buf = buf[-64:]  # 保留 64B 防 chunk 边界截断单词
total = sum(cnt.values())
top = dict(cnt.most_common(400_000))
pickle.dump({"freq": top, "total": total}, open("data/wordfreq.pkl", "wb"))
print(f"scanned {NBYTES/1e6:.0f}MB, {total/1e6:.0f}M words, unique {len(cnt)}, saved top {len(top)}")