---
title: "SwiGLU：三次投影的门控结构与反向传播"
date: "2026-11-10"
tags: ["Transformer", "FFN", "反向传播"]
description: "从逐 token 的通道变换推导 SwiGLU 前后向，区分参数预算、逐元素融合与 Tensor Parallel 配对。"
---

## 什么是 SwiGLU

标准 Transformer FFN 是两层线性 + 激活：`h = W2 · σ(W1x + b1) + b2`。

SwiGLU 把 FFN 改成三路：

```
W1, W2, W3 各为 d → 4d 的投影
h = W3 · (Swish(W1·x) ⊙ (W2·x))
```

多了一个 gate 矩阵 `W3`，但总参数预算和标准 FFN 相同（三路各分配 4d/3）。

## 前向传播

对每个 token：

1. `a = W1 · x` → shape [4d/3]
2. `b = W2 · x` → shape [4d/3]
3. `g = Swish(a) ⊙ b` → 逐元素乘
4. `h = W3 · g` → 回到 d 维

Swish 函数：`Swish(z) = z · σ(z)`，其中 σ 是 sigmoid。

## 反向传播

关键在 gate 的梯度：

```
∂L/∂a = W3ᵀ · g' · b    (g' = Swish'(a))
∂L/∂b = W3ᵀ · Swish(a)
```

两条路径都要走，这是 SwiGLU 比普通 GLU 贵的原因——GLU 只有一条。

## 与 Tensor Parallel 的关系

三路投影天然适合 TP：

- W1 分到 GPU0，W2 分到 GPU1，W3 分到 GPU2
- 中间需要 all-reduce 一次（因为 `⊙` 操作跨 GPU）
- 通信量 = 2 × d × 4d/3 的 all-reduce
