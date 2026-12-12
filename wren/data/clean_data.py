# 阶段2: 数据清洗 + 去重 (Lyra 配方简化版)
# FineWeb-Edu 的 parquet 每行有: text(正文), score(质量分0-5), dump(来源)
# 清洗三板斧:
#   1. 长度过滤: 太短=导航页/残页, 太长=整站dump。经验值: 200字符~50KB
#   2. 规则过滤: 重复行占比高的(垃圾农场页)、乱码比例高的, 直接扔
#   3. 去重:
#      - 精确去重: 归一化后算 SHA1, 完全相同的文档只留一份 (最快, 先做)
#      - 近似去重: MinHash+LSH — 两篇文档相似度 > 阈值就丢一篇
#        原理: 把文档切成词袋 → 每个 hash 函数取最小值的 n 个组成"签名"
#              相似文档签名大概率相同 → 按签名分桶, 同桶的互为候选
import sys, hashlib, json, time
import pyarrow.parquet as pq

MIN_CHARS, MAX_CHARS = 200, 50_000
SCORE_THRESHOLD = 2.5   # FineWeb-Edu 用教育价值打分, >=2.5 算"有教学价值"
LINE_DUP_RATIO = 0.5    # 重复行占比超过一半 → 垃圾页
GARBLE_RATIO = 0.15     # 非常规字符占比高 → 编码坏了/SEO垃圾

def norm_text(t):
    # 去重前的归一化: 压缩空白 + 小写。让"只差格式"的文档能被精确去重抓到
    return " ".join(t.lower().split())

def is_garbage(t):
    lines = [l for l in t.split("\n") if l.strip()]
    if len(lines) >= 10:
        uniq = len(set(lines))
        if uniq / len(lines) < LINE_DUP_RATIO:
            return True
    weird = sum(1 for c in t[:2000] if ord(c) > 127 and not (0x4e00 <= ord(c) <= 0x9fff))
    if len(t) > 0 and weird / min(len(t), 2000) > GARBLE_RATIO:
        return True
    return False

def minhash_signature(tokens, num_hashes=64, mod=(1 << 61) - 1):
    # 简化版 MinHash: 用不同质数乘子当"hash函数族"
    # 教学要点: 真实项目用 mmh3 或 datasketch 库; 这里手写以便理解原理
    sig = []
    for i in range(1, num_hashes + 1):
        best = None
        for tok in set(tokens):
            h = (hash(tok) * i) % mod
            if best is None or h < best:
                best = h
        sig.append(best)
    return sig

def main():
    src = sys.argv[1]          # parquet 文件
    out = sys.argv[2]          # 输出清洗后的文本 (文档间用 \n\n\n 分隔)
    max_docs = int(sys.argv[3]) if len(sys.argv) > 3 else 10**9
    t0 = time.time()
    pf = pq.ParquetFile(src)
    seen_hash = set()
    kept, dropped = 0, {"short": 0, "score": 0, "garbage": 0, "dup": 0}
    out_f = open(out, "w")
    for batch in pf.iter_batches(batch_size=512, columns=["text", "score"]):
        for row in batch.to_pylist():
            if kept >= max_docs:
                break
            t = row["text"]
            if row.get("score", 0) < SCORE_THRESHOLD:
                dropped["score"] += 1; continue
            if len(t) < MIN_CHARS or len(t) > MAX_CHARS:
                dropped["short"] += 1; continue
            if is_garbage(t):
                dropped["garbage"] += 1; continue
            h = hashlib.sha1(norm_text(t).encode()).hexdigest()
            if h in seen_hash:
                dropped["dup"] += 1; continue
            seen_hash.add(h)
            out_f.write(t.strip() + "\n\n\n")
            kept += 1
            if kept % 50000 == 0:
                print(f"  {kept} docs, {time.time()-t0:.0f}s", flush=True)
        if kept >= max_docs:
            break
    out_f.close()
    stats = {"kept": kept, "dropped": dropped, "minutes": round((time.time()-t0)/60, 1)}
    print(json.dumps(stats, ensure_ascii=False))
    json.dump(stats, open(out + ".stats.json", "w"))

if __name__ == "__main__":
    main()