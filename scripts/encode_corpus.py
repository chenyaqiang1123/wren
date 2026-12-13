#!/usr/bin/env python
"""通用流式语料编码器 — train.py 编码路径的独立版, 给"先编码后训练/复用"场景。
用法: python scripts/encode_corpus.py <corpus.txt> <out.ids> <tokenizer.json>
(之前 docstring 写成 <corpus> <tokenizer> <out.ids>, 与实际 argv 顺序相反 —— 照抄会
把 .ids 路径当 tokenizer 文件去 open, 报一个很迷惑的错)
逐行流式, 2000 行一批 encode_batch, int32 追加写盘; 10GB 级语料常驻内存 ~几十 MB。
训练时配套 IDS_FILE=<out.ids> python -m wren.train ... 免重编码。"""
import json, os, sys, time
import numpy as np
from tokenizers import Tokenizer

data_file, ids_path = sys.argv[1], sys.argv[2]
tok_file = sys.argv[3]
meta_path = ids_path + ".meta"
if os.path.exists(ids_path):
    print(f"已存在, 跳过: {ids_path} (FORCE 删掉重编)"); raise SystemExit
tok = Tokenizer.from_file(tok_file)
t0 = time.time(); total = chars = 0; tmp = ids_path + ".tmp"
with open(data_file) as fin, open(tmp, "wb") as fout:
    buf = []
    for n, line in enumerate(fin):
        buf.append(line)
        if len(buf) >= 2000:
            ids = np.fromiter((i for t in tok.encode_batch(buf) for i in t.ids), dtype=np.int32)
            ids.tofile(fout); total += len(ids); chars += sum(map(len, buf)); buf.clear()
            if (n + 1) % 200000 == 0:   # 进度点必须落在 flush 点上 ((n+1)%2000==0), 之前写 n%200000 永远不成立
                print(f"{n/1e3:.0f}k lines, {total/1e6:.0f}M tok, {chars/1e9:.2f}B chars, {time.time()-t0:.0f}s", flush=True)
    if buf:
        ids = np.fromiter((i for t in tok.encode_batch(buf) for i in t.ids), dtype=np.int32)
        ids.tofile(fout); total += len(ids); chars += sum(map(len, buf))
os.replace(tmp, ids_path)
json.dump({"tokens": total, "chars": chars}, open(ids_path + ".meta", "w"))
print(f"DONE {total/1e6:.0f}M tokens, {chars/1e9:.2f}B chars, {time.time()-t0:.0f}s", flush=True)
