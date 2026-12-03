---
title: "PyTorch 显存分配：从 Tensor 生命周期到 OOM 快照"
date: "2026-10-21"
tags: ["PyTorch", "CUDA", "显存"]
description: "区分已分配、等待复用和缓存中的显存，再沿分配事件定位真正需要改变的生命周期与布局。"
---

## 三类显存

PyTorch 的 CUDA 内存分配器维护三种状态：

| 状态 | 含义 | 能否直接释放 |
|------|------|-------------|
| Allocated | 被某个 Tensor 持有 | 不能，除非 Tensor 被销毁 |
| Cached (Free) | 之前分配过，现在空着，缓存池里 | 可以，但 `torch.cuda.empty_cache()` 才真正还给驱动 |
| Reserved | 向驱动预留了但还没分配 | 不能，只能 `torch.cuda.reset_peak_memory_stats()` 清零统计 |

## OOM 快照分析

```python
torch.cuda.memory._record_memory_history()
# ... 触发 OOM ...
torch.cuda.memory._snapshot()  # 导出
```

导出的是 Chrome tracing 格式的 JSON，用 [https://pytorch.org/memory_viz](https://pytorch.org/memory_viz) 打开。

## 定位策略

1. **看时间轴**：找突然暴涨的 `cudaMalloc` 事件
2. **看堆栈**：每个分配事件带调用栈，找到源头
3. **区分**：是模型权重（一次性）还是中间激活（每步都分配）

## 常见坑

- `tensor = tensor.clone()` 不会释放原 tensor，两者共享底层 storage 但各占一份
- `del tensor` 后显存不立刻释放，只是回到 cached 池
- 训练循环里 `out = model(x)` 如果没 `out.backward()`，计算图会一直挂着
