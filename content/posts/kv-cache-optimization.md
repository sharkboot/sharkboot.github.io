---
title: "KV Cache 优化：从 GQA 到 SnapKV"
date: "2026-10-20"
tags: ["推理", "KV Cache", "长上下文"]
description: "从完整因果注意力里的投票与池化推导保留索引，再区分有损选择、GQA 存储、RoPE 位置和生成阶段的增长。"
---

## KV Cache 的瓶颈

长上下文推理中，KV Cache 是显存大头：

```
cache_size = layers × 2(K+V) × heads × seq_len × head_dim × bytes
```

128K 上下文 × 80 层 × 64 头 × 128 dim × FP16 ≈ **160GB**，远超单卡。

## GQA 减少 K 头数

标准 MHA：每个 query 头对应一个 K 头。  
GQA：多个 query 头共享同一个 K/V 头。

Llama-3 70B 用 64 Q 头 + 8 KV 头，KV Cache 直接减 8 倍。

## SnapKV：按重要性选保留

核心思想：不是所有 token 的 KV 都同等重要。

1. **观察窗口**：取最后 W 个 token 的注意力分数
2. **投票**：对每个历史 token，统计它在观察窗口里被多少 query 关注
3. **池化**：取 top-K 个 token 的 KV 保留，其余丢弃

结果：128K 上下文可压到 8K KV 而质量损失 < 3%。

## 与 RoPE 的交互

SnapKV 保留的 token 位置变了，RoPE 的频率索引不能简单 shift——需要重新计算相对位置编码，这是实现里最坑的部分。
