---
id: KB-DL-003
title: 激活函数
category: 深度学习
subcategory: 网络基础
tags: [激活函数, ReLU, GELU, Sigmoid, Softmax, 梯度消失, 神经元死亡]
difficulty: 中级
prerequisites: [KB-DL-001]
related: [KB-DL-002, KB-DL-004, KB-CORE-003, KB-DL-007]
applicable_tasks: [二分类, 多分类, 回归]
data_types: [结构化表格, 图像, 文本]
api: torch.nn.ReLU
updated: 2026-08-02
---

# 激活函数

## 一句话定义

激活函数为神经网络引入非线性，是深层网络能表达复杂函数的唯一原因——没有它，堆一百层也等价于单层线性模型。

## 核心原理

### 常用激活函数对照

| 函数 | 公式 | 输出范围 | 导数范围 | 主要问题 | 用在哪 |
|---|---|---|---|---|---|
| **ReLU** | `max(0,x)` | `[0,∞)` | `{0,1}` | 神经元死亡 | **隐藏层默认** |
| **LeakyReLU** | `max(αx,x)`, α=0.01 | `(-∞,∞)` | `{α,1}` | 多一个超参 | ReLU 出问题时 |
| **ELU** | `x` 或 `α(eˣ-1)` | `(-α,∞)` | `(0,1]` | 计算稍慢 | 需要负值输出时 |
| **GELU** | `x·Φ(x)` | `≈(-0.17,∞)` | 平滑 | 计算稍慢 | **Transformer 标配** |
| **SiLU/Swish** | `x·σ(x)` | `≈(-0.28,∞)` | 平滑 | 计算稍慢 | 现代 CV/LLM |
| **Sigmoid** | `1/(1+e⁻ˣ)` | `(0,1)` | `(0,0.25]` | **严重梯度消失** | **仅二分类输出层** |
| **Tanh** | `(eˣ-e⁻ˣ)/(eˣ+e⁻ˣ)` | `(-1,1)` | `(0,1]` | 梯度消失 | RNN 内部 |
| **Softmax** | `eˣⁱ/Σeˣʲ` | `(0,1)`，和为 1 | — | — | **多分类输出层** |

### 为什么 ReLU 成为默认

| 优点 | 说明 |
|---|---|
| **缓解梯度消失** | 正半轴导数恒为 1，连乘不衰减 |
| **计算极快** | 只需一次比较 |
| **诱导稀疏性** | 约一半神经元输出为 0，有一定正则效果 |
| 无饱和区（正半轴） | 大输入下梯度不衰减 |

### ReLU 的神经元死亡问题

若某个神经元的输入长期为负，其输出恒为 0、梯度恒为 0，**权重再也无法更新**——该神经元永久失活。

**触发条件**：学习率过大导致某次更新把偏置推到很负的值。

**缓解方案**：
1. **降低学习率**（最根本）
2. 用 LeakyReLU / ELU / GELU（负半轴有非零梯度）
3. 用合适的初始化（He）
4. 加 BatchNorm 稳定输入分布

**监控方法**：统计各层激活值中 0 的比例。若某层超过 90% 的输出为 0，说明大量神经元已死。

### Sigmoid 的梯度消失

```
σ'(x) = σ(x)(1-σ(x))     最大值仅 0.25（在 x=0 处）
```

10 层 Sigmoid 网络的梯度最多衰减到 `0.25¹⁰ ≈ 1e-6`——浅层几乎收不到梯度。**这是 2006 年前深度网络无法训练的主要原因**，ReLU 的引入是深度学习复兴的关键技术之一。

### GELU 与现代激活

```
GELU(x) = x · Φ(x)        Φ 为标准正态的累积分布函数
        ≈ 0.5x(1 + tanh(√(2/π)(x + 0.044715x³)))
```

**GELU 相对 ReLU 的差异**：
- 在 0 附近**平滑**（处处可导），而非折角
- 负半轴有小的非零输出，避免完全死亡
- 可解释为"按输入大小随机保留"的期望

**Transformer 系列（BERT、GPT）普遍使用 GELU**；现代 LLM 常用 SwiGLU（SiLU 的门控变体）。

### Softmax 的数值稳定性

直接计算 `exp(x)` 在 x 较大时会溢出。标准做法是减去最大值：

```
softmax(x)ᵢ = exp(xᵢ - max(x)) / Σⱼ exp(xⱼ - max(x))
```

结果数学上等价，但避免溢出。框架内部已实现，自己写时务必注意。

### 输出层激活的选择

| 任务 | 输出层激活 | 配套损失 | PyTorch 写法 |
|---|---|---|---|
| 回归 | **无** | MSE | `nn.MSELoss()` |
| 二分类 | Sigmoid | BCE | **`nn.BCEWithLogitsLoss()`（内含 Sigmoid）** |
| 多分类 | Softmax | CE | **`nn.CrossEntropyLoss()`（内含 Softmax）** |
| 多标签 | Sigmoid（逐类独立） | BCE | `nn.BCEWithLogitsLoss()` |

**关键约定：PyTorch 的 `*WithLogits` 与 `CrossEntropyLoss` 内部已包含激活，模型输出层不要再加。** 重复加会导致梯度错误且数值不稳定。

## 数学表述

| 函数 | 表达式 | 导数 |
|---|---|---|
| ReLU | `max(0,x)` | `1 if x>0 else 0` |
| LeakyReLU | `x if x>0 else αx` | `1 if x>0 else α` |
| ELU | `x if x>0 else α(eˣ-1)` | `1 if x>0 else αeˣ` |
| Sigmoid | `1/(1+e⁻ˣ)` | `σ(x)(1-σ(x))` |
| Tanh | `tanh(x)` | `1 - tanh²(x)` |
| GELU | `x·Φ(x)` | `Φ(x) + x·φ(x)` |
| SiLU | `x·σ(x)` | `σ(x)(1 + x(1-σ(x)))` |
| Softmax | `eˣⁱ/Σeˣʲ` | `sᵢ(δᵢⱼ - sⱼ)`（雅可比） |

## 关键参数

| 参数 | 所属 | 作用 | 推荐值 |
|---|---|---|---|
| `negative_slope` | LeakyReLU | 负半轴斜率 | 0.01（默认）~ 0.2 |
| `alpha` | ELU | 负半轴饱和值 | 1.0 |
| `approximate` | GELU | 是否用 tanh 近似 | `"none"`（精确）/ `"tanh"`（快） |
| `inplace` | ReLU 等 | 原地操作省显存 | True（但可能干扰 autograd，谨慎） |
| `dim` | Softmax | 归一化维度 | 分类任务用 `-1` |

## 适用条件

- 所有神经网络的隐藏层（必需）
- 输出层需要把值映射到特定范围时
- 诊断梯度消失、神经元死亡问题时

## 不适用条件

- **回归任务的输出层不加激活** → 加了会限制输出范围
- **不要在 `CrossEntropyLoss` 前加 Softmax** → 重复计算
- **深层网络不要用 Sigmoid/Tanh 做隐藏层激活** → 梯度消失严重
- **激活函数不能解决所有训练问题** → 学习率、初始化、归一化同样关键
- **不要为了"新"而用冷门激活函数** → ReLU/GELU 已覆盖绝大多数场景，收益差异通常 < 1%

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 输出层加 Softmax + `CrossEntropyLoss` | 重复计算，梯度错误 | 输出 logits |
| 回归输出层加 ReLU | 强制非负，无法预测负值 | 不加激活 |
| 多标签分类用 Softmax | 强制类别互斥 | 用 Sigmoid |
| 深层网络隐藏层用 Sigmoid | 梯度消失 | 用 ReLU/GELU |
| 认为换激活函数能大幅提升效果 | 通常只有 < 1% 差异 | 优先调数据、学习率、架构 |
| 遇到神经元死亡就换 LeakyReLU | 根因常是学习率过大 | 先降学习率 |
| 自己实现 Softmax 不减最大值 | 数值溢出 | 减去 `max(x)` |
| `inplace=True` 用在需要保留原值的地方 | autograd 报错 | 不确定时设 False |

## 最小代码模板

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

# ══ 可视化对比 ═════════════════════════════
def plot_activations():
    x = torch.linspace(-5, 5, 400, requires_grad=True)
    funcs = {
        "ReLU": F.relu, "LeakyReLU": lambda t: F.leaky_relu(t, 0.1),
        "ELU": F.elu, "GELU": F.gelu, "SiLU": F.silu,
        "Sigmoid": torch.sigmoid, "Tanh": torch.tanh,
    }
    fig, axes = plt.subplots(2, len(funcs), figsize=(3.2 * len(funcs), 6))
    for j, (name, f) in enumerate(funcs.items()):
        y = f(x)
        g = torch.autograd.grad(y.sum(), x, retain_graph=True)[0]
        axes[0, j].plot(x.detach(), y.detach()); axes[0, j].set_title(name)
        axes[1, j].plot(x.detach(), g.detach(), color="darkorange")
        axes[1, j].set_title(f"{name} 导数\n最大 {g.max():.3f}")
        for a in axes[:, j]:
            a.grid(alpha=.3); a.axhline(0, c="k", lw=.5); a.axvline(0, c="k", lw=.5)
    plt.tight_layout()

# ══ 梯度消失的量化演示 ═════════════════════
def demo_vanishing_gradient(depth=20):
    """对比 Sigmoid 与 ReLU 网络中浅层的梯度大小。"""
    torch.manual_seed(42)
    results = {}
    for name, act in [("Sigmoid", nn.Sigmoid), ("Tanh", nn.Tanh), ("ReLU", nn.ReLU)]:
        layers = []
        for _ in range(depth):
            layers += [nn.Linear(64, 64), act()]
        layers.append(nn.Linear(64, 1))
        model = nn.Sequential(*layers)

        x = torch.randn(32, 64)
        model(x).sum().backward()
        first = model[0].weight.grad.norm().item()
        last = model[-1].weight.grad.norm().item()
        results[name] = (first, last, last / (first + 1e-12))

    print(f"{depth} 层网络的梯度传播:")
    print(f"{'激活':10s} {'第一层梯度':>14s} {'最后层梯度':>14s} {'衰减倍数':>12s}")
    for k, (f, l, r) in results.items():
        print(f"{k:10s} {f:14.3e} {l:14.3e} {r:12.1f}x")
    print("Sigmoid 的第一层梯度比 ReLU 小几个数量级 → 浅层学不动")

demo_vanishing_gradient(depth=20)

# ══ 神经元死亡监控 ═════════════════════════
class DeadNeuronMonitor:
    """统计每层 ReLU 输出中 0 的比例，超过阈值告警。"""
    def __init__(self, model, threshold=0.9):
        self.stats, self.threshold, self.handles = {}, threshold, []
        for name, m in model.named_modules():
            if isinstance(m, (nn.ReLU, nn.LeakyReLU)):
                self.handles.append(m.register_forward_hook(self._make_hook(name)))

    def _make_hook(self, name):
        def hook(module, inp, out):
            self.stats[name] = (out == 0).float().mean().item()
        return hook

    def report(self):
        for name, ratio in self.stats.items():
            flag = "  ⚠ 大量神经元死亡（先降学习率，再考虑换 LeakyReLU）" \
                   if ratio > self.threshold else ""
            print(f"{name:30s} 零输出比例 {ratio:.1%}{flag}")

    def close(self):
        for h in self.handles: h.remove()

# 用法：
# monitor = DeadNeuronMonitor(model)
# model(batch); monitor.report(); monitor.close()

# ══ 输出层与损失的正确配对 ═════════════════
logits = torch.randn(8, 5)                    # 模型输出，未经激活
labels_multi = torch.randint(0, 5, (8,))
labels_binary = torch.randint(0, 2, (8, 1)).float()
labels_ml = torch.randint(0, 2, (8, 5)).float()

# ✅ 多分类：直接传 logits
loss_multi = nn.CrossEntropyLoss()(logits, labels_multi)
# ✅ 二分类：直接传 logits
loss_bin = nn.BCEWithLogitsLoss()(logits[:, :1], labels_binary)
# ✅ 多标签：Sigmoid 语义，逐类独立
loss_ml = nn.BCEWithLogitsLoss()(logits, labels_ml)
# ❌ 错误：重复 softmax
# nn.CrossEntropyLoss()(F.softmax(logits, -1), labels_multi)

print(f"\n多分类 {loss_multi:.4f} | 二分类 {loss_bin:.4f} | 多标签 {loss_ml:.4f}")

# 推理时才手动加激活获取概率
probs = F.softmax(logits, dim=-1)
print(f"推理概率和 = {probs.sum(-1)[:3]}")

# ══ 数值稳定的 Softmax 实现 ════════════════
def stable_softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))    # ★ 减最大值
    return e / e.sum(axis=-1, keepdims=True)

big = np.array([[1000., 1001., 1002.]])
print(f"\n稳定实现: {stable_softmax(big)}")
# 直接 np.exp(big) 会溢出为 inf

# ══ 选择建议 ═══════════════════════════════
GUIDE = {
    "隐藏层-通用":     "ReLU（默认，快且够用）",
    "隐藏层-Transformer": "GELU",
    "隐藏层-现代LLM":  "SiLU / SwiGLU",
    "隐藏层-出现死亡": "先降学习率；仍不行用 LeakyReLU/ELU",
    "隐藏层-RNN内部":  "Tanh（架构内置）",
    "输出层-回归":     "无激活",
    "输出层-二分类":   "无（用 BCEWithLogitsLoss）",
    "输出层-多分类":   "无（用 CrossEntropyLoss）",
    "输出层-多标签":   "无（用 BCEWithLogitsLoss）",
}
for k, v in GUIDE.items():
    print(f"{k:22s} → {v}")
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-DL-001 | 激活函数是神经元的组成部分 |
| 相关 | KB-DL-002 | 激活函数的导数决定梯度传播 |
| 相关 | KB-CORE-003 | 输出层激活必须与损失函数配对 |
| 相关 | KB-DL-004 | BatchNorm 可缓解激活分布问题 |
| 应用 | KB-DL-007 | Transformer 使用 GELU |

## 检索关键词

激活函数, activation function, ReLU, LeakyReLU, PReLU, ELU, GELU, SiLU, Swish, SwiGLU, Sigmoid, Tanh, Softmax, 非线性, nonlinearity, 梯度消失, vanishing gradient, 神经元死亡, dying ReLU, 饱和, saturation, logits, 数值稳定, numerical stability, BCEWithLogitsLoss, CrossEntropyLoss, 输出层激活
