#!/bin/bash
# 从 ModelScope 镜像下载 FineWeb-Edu 分片 (比 HF 直连快 ~14x)
cd "$(dirname "$0")"
BASE="https://www.modelscope.cn/api/v1/datasets/HuggingFaceFW/fineweb-edu/repo?Revision=master&FilePath="
dl() {
  local path="$1" out="$2"
  for attempt in 1 2 3 4 5; do
    curl -sL -C - --retry 5 --retry-delay 5 -o "$out" "${BASE}${path}" && \
      [ $(stat -f%z "$out" 2>/dev/null || echo 0) -gt 2000000000 ] && { echo "OK $out $(du -h "$out"|cut -f1)"; return 0; }
    echo "retry $attempt: $path"
    sleep $((attempt*10))
  done
  echo "FAILED $path"
  return 1
}
dl "data/CC-MAIN-2016-30/train-00000-of-00013.parquet" "data/shards/ms/shard_2016.parquet" &
dl "data/CC-MAIN-2022-21/train-00000-of-00026.parquet" "data/shards/ms/shard_2022.parquet" &
wait
echo "ALL DONE"
