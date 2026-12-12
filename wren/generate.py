# 阶段1: 推理/生成脚本 —— 验证训练效果
# 原理: 生成 = 把当前序列喂给模型 → 取最后一个位置的 logits → 按策略采样下一个 token → 拼回去循环
# temperature: logits 除以 T 再 softmax。T<1 更保守(重复多), T>1 更随机(可能乱码)
# top_k: 每步只在概率最高的 k 个候选里采样, 砍掉长尾乱码来源
import sys
import mlx.core as mx
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer

def generate(model, tok, prompt, max_new=200, temperature=0.8, top_k=40, seed=0):
    ids = tok.encode(prompt).ids
    key = mx.random.key(seed)
    cur = mx.array([ids])
    for _ in range(max_new):
        logits = model(cur)[0, -1]              # 只关心最后一个位置
        logits = logits / max(temperature, 1e-6)
        if top_k:
            # 坑: MLX 0.32 的 topk 返回值是升序! [0] 才是第k大, [-1]是最大值(会让top_k退化成贪心)
            threshold = mx.topk(logits, top_k)[0]
            logits = mx.where(logits < threshold, mx.finfo(logits.dtype).min, logits)
        key, sub = mx.random.split(key)  # 每步换新 key! 否则同一随机数→同一排名→死循环
        nxt = mx.random.categorical(logits[None], key=sub)
        cur = mx.concat([cur, nxt.reshape(1, 1)], axis=1)
    return tok.decode(cur[0].tolist())

if __name__ == "__main__":
    ckpt = sys.argv[1]
    tok_file = sys.argv[2]
    prompt = sys.argv[3] if len(sys.argv) > 3 else "Call me Ishmael."
    temp = float(sys.argv[4]) if len(sys.argv) > 4 else 0.8
    topk = int(sys.argv[5]) if len(sys.argv) > 5 else 40
    import json
    cfg = json.load(open(ckpt + "/config.json"))
    model = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    import mlx.utils as mpu
    flat = mx.load(ckpt + "/model.safetensors")  # {"tok_emb.weight": array, ...} 扁平字典
    nested = mpu.tree_unflatten(flat)  # 还原成模型的嵌套结构
    model.update(nested)
    tok = Tokenizer.from_file(tok_file)
    print(generate(model, tok, prompt, temperature=temp, top_k=topk))