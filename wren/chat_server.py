# 阶段6c: 流式聊天服务器 —— OpenAI 兼容 API (stdlib, 零依赖)
# 生产三件套在这里凑齐: ① KV cache (kvcache.forward_kv) ② 流式输出 (SSE) ③ chat template
# chat template 原理: LLM 只认"一条扁平 token 序列", 多轮对话是序列化出来的 ——
#   我们 SFT 用的模板是 "### Instruction:\n{u}\n\n### Response:\n{a}", 模型见过 1170 遍这个格式,
#   所以续写会"自然地"扮演助手。换模板 = 换行为, 这就是为什么模板是训练数据的一部分。
# API: POST /v1/chat/completions  {"messages":[{"role":"user","content":"..."}], "stream":true}
#   stream=true → SSE: 每生成一个 token 推一个 "data: {...}" 块, 结尾 "data: [DONE]"
#   与 OpenAI 协议同构 → 任何 OpenAI 客户端 (SDK/聊天 UI) 改个 base_url 就能用
import codecs, json, re, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
import mlx.core as mx
import mlx.utils as mpu
from wren.minigpt import MiniGPT
from tokenizers import Tokenizer
from wren.kvcache import forward_kv

# ---- 流式词典 detokenizer (阶段6d: 词边界重建) ------------------------------------
# 问题链: 语料是 web 文本, 唯一字符 45% 是 CJK → BPE 字母表 9424 个单字符 (5931 汉字)
#   吃掉词表预算 → 16384 = 9424 单字符 + 仅 6959 merge → 英语单词合并不足,
#   'Container' 碎成 Con|tain|er。encode/训练两侧一致所以模型没问题, 坏的是 decode 侧:
#   无 pre_tokenizer 的 BPE, HF decode 在每对 token 间插空格 → "Con tain er"。
# 重建: 词频 LM 分词 DP —— 把碎片切成"词"(每词 = 相邻碎片的拼接), 总分 = Σ -log P(词), 取最小。
#   为什么最终是频率而不是二值命中: web2 是 23.6 万词的扁平集合, con/tor/der/en 都算"词",
#   Con|tain|er 与 Container 平局 (各 1 命中), 平局裁决粘不回 Container。语料自带频率是真信号:
#   P(container) >> P(con) → -log P 直接裁决; [To][Render] 也靠频率赢 [ToR][en][der]。
#   多碎片拼接 (k>1) 只允许拼出词表内词 → 数字/标点不被粘走 (20|21 不粘成 2021)。
#   表缺失时全体 floor → 退化为逐碎片加空格 (= 修复前的样子, 安全降级)。
# 流式稳定: 词最长 K=6 个碎片 → len(pending) > K 时首段的切分已定, 逐段定格输出, diff 不回退。
import math, pickle, os
FREQ, TOTAL = {}, 1.0
FLOOR = -math.log(0.5)
if os.path.exists("data/wordfreq.pkl"):
    _d = pickle.load(open("data/wordfreq.pkl", "rb"))
    FREQ = _d["freq"]
    TOTAL = float(_d["total"])
    FLOOR = -math.log(0.5 / TOTAL)   # 未登录词: 加 0.5 伪计数
JOIN_K = 6

# 闸门③的词表: 自身即完整虚词/高频词的碎片不许参与拼合 ——
#   为什么不用频率阈值: HTML 垃圾让单字母 "词" 频次爆炸 (s=1080万, t=240万), 与真虚词 i/a 同一量级,
#   阈值分不开; 虚词是封闭集合, 显式列出才可靠。
#   原理: 虚词在语料里必然独立成词 (后跟空格), 参与拼合拼出来的多是假词 (Iam ← HTML 里的 IAm)。
FUNCWORDS = set(("i a an the this that these those is am are was were be been being to of in on at by for from "
    "with without into onto and or but not no yes it its as so such there here where when then than very just "
    "also may can will would should could do does did has have had up down out off again once if else while "
    "because all some any each few more most other another about around between through during before after "
    "above below who whom which what why how he she them his her ours yours mine me him us they we").split())

ORDINALS = {"st", "nd", "rd", "th"}
# 排版惯例: 英文里 左开括号/引号 前有空格, 右闭括号 后有空格 ——
# 所以 "(" 只作段首不向左粘, ")" 只向右粘前一个数字词。
OPENERS = "([{\"'`"
CLOSERS = ")]}\"'`"

def _wordy(p):
    # 片类别: 1=含字母 2=纯数字 0=其他标点
    if re.search(r"[A-Za-z]", p):
        return 1
    return 2 if p.isdigit() else 0

class StreamDetok:
    def __init__(self):
        self.pend = []
    def _score(self, letters):
        return FLOOR if not letters else -math.log(FREQ.get(letters, 0.5) / TOTAL)
    def _first_cut(self, pieces):
        n = len(pieces)
        best = [None] * (n + 1)
        best[n] = (0.0, n)   # (累计 -logP, 切点)
        for i in range(n - 1, -1, -1):
            b = None
            for k in range(1, min(JOIN_K, n - i) + 1):
                letters = re.sub(r'[^A-Za-z]', '', ''.join(pieces[i:i + k])).lower()
                if k > 1:
                    # 三道闸:
                    # ① 字母片×非字母片混拼 → 禁 (110+million 不粘 110million, ?+Iam 不粘 ?Iam)
                    # ② 全字母片: 拼出的串必须是词表内词 (防生碎片互粘)
                    # ③ 全字母片: 任一片自身是高频词 (p≥5e-4, 如 I/the/in) → 禁 ——
                    #    高频词在语料里必然独立成词(后面跟空格), 参与拼合的多半是假词
                    #    (Iam 来自 HTML 里的 IAm, 频次表分不开, 但 I 自身 p=2e-3 能分开)
                    ks = {_wordy(p) for p in pieces[i:i + k]}
                    if 2 in ks:
                        # 数字参与的混拼, 只开三个窄口径:
                        if ks == {2}:     # ① 纯数字: 20+17 → 2017
                            pass
                        elif (k == 2 and ks == {2, 1} and pieces[i].isdigit()
                              and len(pieces[i]) == 1
                              and re.sub(r"[^A-Za-z]", "", pieces[i + 1]).lower() in ORDINALS):
                            pass          # ② 序数: 1+st → 1st
                        elif (k == 2 and ks == {2, 0} and pieces[i].isdigit()
                              and not re.search(r"[0-9A-Za-z]", pieces[i + 1])):
                            pass          # ③ 尾部纯标点右粘: 2+) 2+. 2+! → 2) 2. 2!
                        else:
                            continue      # 其余 (110+million, )+2017) 禁
                    else:                 # 字母±标点: you+? → you?, parameters+.
                        if letters not in FREQ:
                            continue
                        if any(re.sub(r"[^A-Za-z]", "", p).lower() in FUNCWORDS for p in pieces[i:i + k]):
                            continue
                        # ④ 左开括号/引号不向左粘 (英文排版惯例: Render 后是空格再括号)
                        if any(p[0] in OPENERS for p in pieces[i + 1:i + k]):
                            continue
                        # ⑤ 尾部标点只向左粘不向右粘 (.Taco ✗, you? ✓; 开括号/引号例外可右粘)
                        if not re.search(r"[A-Za-z]", pieces[i][0]) and pieces[i][0] not in OPENERS:
                            continue
                sc = self._score(letters) + best[i + k][0]
                if b is None or sc < b[0]:
                    b = (sc, i + k)
            if b is None:      # 保险: k=1 恒可行, 理论到不了这
                b = (self._score(re.sub(r'[^A-Za-z]', '', pieces[i]).lower()), i + 1)
            best[i] = b
        return best[0][1]

    def feed(self, piece):
        """每生成一个碎片调用; 返回本次可定格的增量 (已含段后空格)"""
        self.pend.append(piece)
        out = []
        while len(self.pend) > JOIN_K:
            cut = self._first_cut(self.pend)
            seg = ''.join(self.pend[:cut])
            del self.pend[:cut]
            out.append(seg + (" " if seg != "\n" else ""))
        return out
    def flush(self):
        out = []
        while self.pend:
            cut = self._first_cut(self.pend)
            out.append(''.join(self.pend[:cut]))
            del self.pend[:cut]
        return "".join(s + (" " if s != "\n" else "") for s in out)

USE_BYTES = False   # __main__ 里按词表自动选: 32k 字节级 → bytes, 16k 旧词表 → wordfreq DP

def _byte_inv():
    """GPT-2 bytes_to_unicode 的逆表: 字符 → 原始字节。
    可打印字节 (33-126, 161-172, 174-255) 是不动点; 其余 96 个字节映射到 U+0100+。
    词表前 256 项用的是裸 chr(b), 所以表里查不到的控制字符直接取 ord()。"""
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(0x100):
        if b not in bs:
            bs.append(b); cs.append(0x100 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}

BYTE_INV = _byte_inv()

def piece_to_bytes(tok, tid):
    """token id → 它在原文中的真实字节 (无损, 不经 decoder 的 UTF-8 拼接)。
    坑: tok.decoder.decode 会把被拆开的半个多字节字符吃成 U+FFFD —— 必须走逆表。
    BYTE_INV 只收 <256 的字符; 若模型采样出词表外碎片带 ord>255 的字符, 之前
    ord(c) 直接进 bytes() 会抛 ValueError → 500。现在显式截断报错更安全: 跳过该字符。"""
    out = bytearray()
    for c in tok.id_to_token(tid):
        b = BYTE_INV.get(c)
        if b is not None:
            out.append(b)
        elif ord(c) < 256:
            out.append(ord(c))     # 前 256 项裸 chr(b) 的控制字符
        # 其余 (模型幻觉出的词表外字符) 跳过, 不再炸请求
    return bytes(out)

class ByteStreamDetok:
    """字节级词表的流式 detok —— 旧词表 StreamDetok 的退役替身。
    old vocab 的碎片是"半个词", 要靠词频 DP 拼词边界;
    byte-level 的碎片是"半个 UTF-8 字符"(一个多字节字符被拆进相邻两个 token),
    所以只需一个增量 UTF-8 解码器: 每步喂进该 token 的原始字节,
    完整字符立即吐出, 半个字符留在解码器内部等下一口。无损、无词表、零调参。"""
    def __init__(self):
        # errors="replace": 模型偶发吐出非法 UTF-8 字节序列时解码器抛 UnicodeDecodeError
        # → 整个请求 500。replace 让坏字节落成一个 U+FFFD, 其余照常流出去
        self.dec = codecs.getincrementaldecoder("utf-8")(errors="replace")
    def feed(self, raw: bytes):
        # 返回 list 而不是 str: 与 StreamDetok.feed 同构, 消费端 `for d in feed(...)`
        # 对两类 detok 一致。之前返回 str → 消费端逐"字符"迭代, 一个多字符碎片
        # 被拆成一帧一帧的 SSE, tok/s 数的是字符不是 token
        s = self.dec.decode(raw)
        return [s] if s else []
    def flush(self) -> str:
        return self.dec.decode(b"", final=True)

def build_prompt(messages):
    # 把多轮对话序列化成训练时见过的模板; 结尾停在 "### Response:\n" 等模型续写
    s = ""
    for m in messages:
        if m["role"] == "user":
            s += f"### Instruction:\n{m['content']}\n\n### Response:\n"
        else:  # assistant: 历史回答照抄, 让模型知道自己之前说过什么
            s += m["content"] + "\n\n"
    return s

def sample_logits(last, temperature, top_k, prev_ids=None, rep=1.15):
    last = last / max(temperature, 0.4)   # 部署层护栏: dsh 可能发 temperature=0 (贪心) → 小模型必然退化成复读机, 钳到 0.4
    if prev_ids:
        # 重复惩罚 (production 标配, HF generate 叫 repetition_penalty): 出现过的 token logit 打折, 逼模型换新词
        # mlx 0.32 没有 scatter/one_hot/布尔索引 → put_along_axis 构造乘法惩罚向量
        # HF 惯例: logit>0 除以 penalty, logit<0 乘以 penalty (惩罚对称但方向相反)
        seen_a = mx.array(sorted(set(prev_ids)), dtype=mx.uint32)
        lg = mx.take(last, seen_a)                       # 已出现 token 的 logits (n,)
        pen = mx.where(lg > 0, 1.0 / rep, rep)            # 对应的乘性因子 (n,)
        pvec = mx.put_along_axis(mx.ones_like(last)[None], seen_a[None], pen[None], axis=1)
        last = last * pvec.reshape(-1)
    if top_k:
        thr = mx.topk(last, top_k)[0]
        last = mx.where(last < thr, mx.finfo(last.dtype).min, last)
    return last

def generate_stream(prompt, max_new=256, temperature=0.7, top_k=40, seed=0, stats=None):
    """生成器: 每步 yield 一个 token 的文本增量 —— SSE 流式的地基
    stats: 传一个 dict 进来, 生成结束 (或提前 EOS) 后写入 {"tokens": 实际 token 数} ——
    yield 的是文本碎片, 调用方数碎片只能数出"字符", tok/s 和 finish_reason 都要真 token 数"""
    # 坑: ThreadingHTTPServer 的工作线程里 MLX stream 绑定会炸 ("no Stream in current thread")
    #   → 生产教训: 别跟线程模型较劲, 让 MLX 计算留在主线程 (单线程 HTTPServer);
    #   真·生产用 fastapi+uvicorn / async 服务, 但底层算子调用路径完全一样
    yield from _generate_stream_inner(prompt, max_new, temperature, top_k, seed, stats)

def _generate_stream_inner(prompt, max_new, temperature, top_k, seed, stats=None):
    ids = TOK.encode(prompt).ids
    if stats is not None:
        stats["prompt"] = len(ids)   # usage.prompt_tokens 之前写死 0
    if len(ids) > cfg["block_size"]:  # 训练上下文 512; 截尾保留最近内容, RoPE 外推本来就衰减
        ids = ids[-cfg["block_size"]:]
    key = mx.random.key(seed)
    cache = [None] * len(MODEL.blocks)
    cur = mx.array([ids])
    logits = forward_kv(MODEL, cur, 0, cache)   # prefill
    seen = []
    detok = ByteStreamDetok() if USE_BYTES else StreamDetok()   # 见两类各自的文件头注释
    for i in range(max_new):      # → 碎片进 StreamDetok, 词典 DP 重建词边界 (见文件头)
        last = sample_logits(logits[0, -1], temperature, top_k, seen)
        key, sub = mx.random.split(key)
        nxt = int(mx.random.categorical(last[None], key=sub)[0])
        if nxt == 0:   # EOS: SFT 时模板尾部有 EOS, 模型学会了自己收尾 → finish_reason=stop 而非 length
            break
        seen.append(nxt)
        raw = piece_to_bytes(TOK, nxt) if USE_BYTES else TOK.decode([nxt])
        for d in detok.feed(raw):
            yield d
        cur = mx.array([[nxt]])
        logits = forward_kv(MODEL, cur, len(ids) + i, cache)
    tail = detok.flush()   # 剩余碎片 (不足 JOIN_K+1) 全部切完
    if tail:
        yield tail
    if stats is not None:
        stats["tokens"] = len(seen)   # EOS 提前 break 时就是真实产出数

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        if self.path == "/v1/models":
            body = json.dumps({"object": "list", "data": [{"id": "minigpt-sft", "object": "model"}]}).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)
        else:
            self.send_error(404)
    def do_POST(self):
        if self.path != "/v1/chat/completions":
            self.send_error(404); return
        n = int(self.headers.get("Content-Length", 0))
        req = json.loads(self.rfile.read(n))
        with open("reqlog.jsonl", "a") as f:  # 调试: 记录客户端真实请求
            f.write(json.dumps({"headers": dict(self.headers), "req": req}, ensure_ascii=False)[:200000] + "\n")
        prompt = build_prompt(req.get("messages", []))
        temp = float(req.get("temperature", 0.7))
        max_new = int(req.get("max_tokens") or req.get("maxTokens") or req.get("max_completion_tokens") or 256)
        if req.get("stream"):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-cache")
            self.end_headers()
            t0 = time.time(); stats = {}
            for chunk in generate_stream(prompt, max_new=max_new, temperature=temp, stats=stats):
                delta = {"id": "chatcmpl-minigpt", "object": "chat.completion.chunk", "model": "minigpt-sft", "created": int(time.time()), "choices": [{"index": 0, "delta": {"content": chunk}, "finish_reason": None}]}
                self.wfile.write(f"data: {json.dumps(delta, ensure_ascii=False)}\n\n".encode())
                self.wfile.flush()
            # OpenAI 协议: [DONE] 之前必须有最后一个带 finish_reason 的 chunk, 否则客户端报
            # "Stream ended without finish_reason" (dsh/pi-ai 严格要求)
            # finish_reason 按真 token 数判: 之前数的是 SSE 帧 (≈字符), 中文一字一帧
            # 轻松超 max_new → 正常说完也被标 "length"
            ntok = stats.get("tokens", max_new)
            final = {"id": "chatcmpl-minigpt", "object": "chat.completion.chunk", "model": "minigpt-sft",
                     "created": int(time.time()),
                     "choices": [{"index": 0, "delta": {}, "finish_reason": "stop" if ntok < max_new else "length"}]}
            self.wfile.write(f"data: {json.dumps(final, ensure_ascii=False)}\n\n".encode()); self.wfile.flush()
            self.wfile.write(b"data: [DONE]\n\n"); self.wfile.flush()
            sys.stderr.write(f"[stream] {ntok} tokens in {time.time()-t0:.1f}s = {ntok/(time.time()-t0):.0f} tok/s\n")
        else:
            stats = {}
            chunks = list(generate_stream(prompt, max_new=max_new, temperature=temp, stats=stats))
            text = "".join(chunks); ntok = stats.get("tokens", max_new)
            resp = {"id": "chatcmpl-minigpt", "object": "chat.completion", "model": "minigpt-sft", "created": int(time.time()), "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop" if ntok < max_new else "length"}],
                    "usage": {"prompt_tokens": stats.get("prompt", 0), "completion_tokens": ntok,
                              "total_tokens": stats.get("prompt", 0) + ntok}}  # 之前 prompt 写死 0, completion 数的是 len(text) 字符数
            body = json.dumps(resp, ensure_ascii=False).encode()
            self.send_response(200); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body))); self.end_headers(); self.wfile.write(body)

if __name__ == "__main__":
    CKPT = sys.argv[1] if len(sys.argv) > 1 else "ckpt_sft"
    PORT = int(sys.argv[2]) if len(sys.argv) > 2 else 8012
    cfg = json.load(open(CKPT + "/config.json"))
    TOK = Tokenizer.from_file(sys.argv[3] if len(sys.argv) > 3 else os.environ.get("TOK_FILE", "data/bpe_16k.json"))
    detok_mode = os.environ.get("DETOK", "auto")
    USE_BYTES = (detok_mode == "bytes") if detok_mode in ("bytes", "wordfreq") else TOK.get_vocab_size(True) > 16384
    MODEL = MiniGPT(cfg["vocab_size"], cfg["n_embd"], cfg["n_head"], cfg["n_layer"], cfg["block_size"])
    MODEL.update(mpu.tree_unflatten(mx.load(CKPT + "/model.safetensors")))
    print(f"serving {CKPT} on :{PORT}  tok={TOK.get_vocab_size(True)} detok={'bytes' if USE_BYTES else 'wordfreq'}  (POST /v1/chat/completions)", flush=True)
    HTTPServer(("127.0.0.1", PORT), Handler).serve_forever()
