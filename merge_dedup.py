# 实验A: 跨分片全局去重合并
# 原理: 不同年份的 CommonCrawl 快照之间有重复页面(同一文章被多次抓取/镜像站转载)。
#       单分片内去重(clean_data.py)抓不到跨文件重复 → 这里做全局 SHA1 精确去重。
# 用法: merge_dedup.py out.txt in1.txt in2.txt ...
# 文档分隔符: \n\n\n (三个换行), 与 clean_data.py 输出一致
import sys, hashlib, time

def norm(t):
    return " ".join(t.lower().split())

def main():
    out_path = sys.argv[1]
    in_paths = sys.argv[2:]
    t0 = time.time()
    seen = set()
    kept = dup = 0
    with open(out_path, "w") as out:
        for p in in_paths:
            file_kept = file_dup = 0
            with open(p) as f:
                doc = []
                for line in f:
                    doc.append(line)
                    if line.strip() == "":
                        # 攒到一个 \n\n\n 边界 = 一篇文档结束
                        text = "".join(doc).strip()
                        doc = []
                        if not text:
                            continue
                        h = hashlib.sha1(norm(text).encode()).hexdigest()
                        if h in seen:
                            file_dup += 1
                            continue
                        seen.add(h)
                        out.write(text + "\n\n\n")
                        file_kept += 1
                        kept += 1
                if doc and "".join(doc).strip():
                    text = "".join(doc).strip()
                    h = hashlib.sha1(norm(text).encode()).hexdigest()
                    if h not in seen:
                        seen.add(h); out.write(text + "\n\n\n"); kept += 1; file_kept += 1
            print(f"  {p}: kept={file_kept} dup={file_dup}", flush=True)
    mins = (time.time() - t0) / 60
    print(f"总计: kept={kept} 跨文件重复剔除={dup} 用时{mins:.1f}分钟", flush=True)

if __name__ == "__main__":
    main()
