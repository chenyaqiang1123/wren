# 07 推理与部署:量化、KV-cache、流式 detok、SSE 服务器

> 关键脚本:`wren/quantize_demo.py` `wren/kvcache.py` `wren/chat_server.py` `wren/data/build_wordfreq.py`
> 部署:launchd 常驻 `:8012`,OpenAI 兼容接口挂进 dsh 聊天客户端

训练完只是有了权重。这一站把 110M 模型变成一个**能聊天的服务**:
采样、KV-cache、流式 detokenizer、HTTP/SSE,全部手写。

## 量化:MLX `nn.quantize`

把 fp32 权重压到 4/8 bit 整数 + 每组一个 scale/zero-point:

| 精度 | 体积 | val loss | 代价 |
|---|---|---|---|
| fp32 | 441 MB | 2.6908 | — |
| 8-bit | 124 MB | 2.6904 | ≈0 |
| 4-bit | 69 MB | 2.7112 | +0.02,体积 1/6.4 |

```python
def quantize(model, bits=4, group_size=64):
    # group_size=64: 每 64 个权重共享一组 scale/zero-point
```

原理一句话:权重的动态范围在 64 个一组内很窄,组内量化误差小;
group_size 越小越准、体积越大。4-bit 的 +0.02 loss 是白送的。

## KV-cache:增量解码的命根子

自回归生成每步只算 1 个新 token,但朴素做法每步重算整个序列的
attention——O(T²) 重复计算。观察:

- 旧 token 的 **K、V 向量不随新 token 出现而改变**(因果性)
- → 按层缓存 K/V,新 token 只算自己的 q/k/v,和缓存拼接

```python
# 每层缓存: k_cache[l], v_cache[l]
# 新 token: q = W_q(x) (1个位置), K/V 拼接缓存
# 注意: 增量解码没有 causal mask (只有一行 q, 全部可见)
# 注意: RoPE 用 rope_offset = 缓存长度, 位置不能从 0 重算
```

实测 200 token 生成:无 cache 每步重算全序列,有 cache 每步只算 1 个位置。

## 流式服务器:chat_server.py(stdlib)

```
http.server.HTTPServer → /v1/chat/completions (SSE)
    build_prompt: messages → chat template → 一次前向出第一个 token
    采样: temperature + top-k (k=40)
    循环: KV-cache 增量 → detok → 攒句 → yield "data: {...}\n\n"
    EOS 0 或 max_tokens(256, 客户端可调) → "data: [DONE]"
```

launchd 常驻(`com.minigpt.chatserver`),dsh 侧在 `cordis.patch.yml`
注册 `minigpt-local` provider——小模型以 OpenAI 兼容身份接入聊天客户端。

## 最大的坑:流式 detokenizer

旧词表丢空格 + HF batch decode 盲插空格 → 流式输出碎成
`'Con tain er'`。修复(全在 `wren/chat_server.py` 里):

### 词频语言模型 + 动态规划

`wren/data/build_wordfreq.py` 扫 400MB 训练语料 → 40 万高频词 Counter(16.5 亿词次)。
解码时拿一段连续 piece,DP 求**最优切分**:相邻 piece 拼起来是高频词
→ 粘;是单词碎片 → 保持;OOV 且不在词表 → 加空格隔开。

### 五道闸门(防误粘)

流式场景 piece 一个个到达,决策必须保守:

1. **功能词保护**:`the/a/is` 等 25 词永远独立,不被左右粘走
2. **FREQ 成员**:拼出的串在词频表里才允许粘
3. **数字规则**:`1 6384` 的碎片拼接有专门路径
4. **JOIN_K=6**:最多看后 6 个 piece 再决定当前接缝
5. **标点只向左粘** + 开括号例外(`.Taco` 右粘、`( 1st` 处理)

### 部署侧的三个运维事实

- launchd 管进程:`launchctl kickstart -k gui/$(id -u)/com.minigpt.chatserver`
- max_tokens 客户端可调:`"max_tokens": 4096` 直接生效
- 单元测试 harness:从 chat_server.py 里 splice 出 detok 函数段独立跑,
  12 个用例 + e2e 验证 `'1. Taco is a brick, 240 cm ( 7" )...'`

## 这一站的教训

- **detok 是推理栈里最被低估的部分**:训练时没人看它,上线后第一眼就看到它
- **静默错误最贵**:int32 溢出、batch decode 插空格——都不报错,只让输出变丑
- 修 token 器的病要换词表(08 章),但 detok 手术让旧词表**先活了下来**
## 尾声:字节级词表时代,手术刀退役

08 章的 bpe_32k 是 GPT-2 式字节级词表:token 字符串用 Unicode 字符
承载**原始字节**(如 `Ġ`=空格、`ð`=0xF0)。旧 detok 的两个前提都不再成立:

- 空格不再丢失(字节级重建,`Ġ` 就是空格本身)→ wordfreq DP 无用武之地
- 但多了新坑:`tok.decoder.decode()` 把 token 字符串按 UTF-8 拼回去,
  **被拆开的半个多字节字符会变成 U+FFFD** —— 字节悄悄丢了

修复两步(见 `chat_server.py`):

1. **`piece_to_bytes`**:GPT-2 `bytes_to_unicode` 的逆表,token id → 原文
   真实字节,不走 decoder,零损耗
2. **`ByteStreamDetok`**:Python stdlib 增量 UTF-8 解码器,半个字符自动
   攒在解码器内部等下一口,flush() 收尾——40 行取代 300 行 DP 手术

按词表大小自动选路(`DETOK=auto|bytes|wordfreq`),16k 旧词表仍走手术刀。

顺带记录一个词表 quirk:前 256 项裸 `chr(b)` 与 `bytes_to_unicode` 字符
不一致,96 个非打印字节(tab、控制符)的单字节 token 在词表里不可达,
encode 时静默丢弃——web 语料影响可忽略,但要知道它存在。
