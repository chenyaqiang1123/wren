# 实验A: 下载 FineWeb-Edu sample-10BT 分片 (跨年份: 2016 + 2022)
from huggingface_hub import hf_hub_download
import time, os
files = [
    "data/CC-MAIN-2016-30/train-00000-of-00013.parquet",
    "data/CC-MAIN-2022-21/train-00000-of-00026.parquet",
]
for f in files:
    for attempt in range(1, 6):
        try:
            out = hf_hub_download("HuggingFaceFW/fineweb-edu", f, repo_type="dataset",
                                  local_dir="data/shards")
            print("下载完成:", out, os.path.getsize(out)//1024//1024, "MB", flush=True)
            break
        except Exception as e:
            print(f"第{attempt}次失败: {type(e).__name__}: {e}", flush=True)
            time.sleep(10 * attempt)
    else:
        raise SystemExit(f"下载失败: {f}")
print("ALL DONE", flush=True)
