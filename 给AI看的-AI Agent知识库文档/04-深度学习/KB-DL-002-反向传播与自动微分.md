---
id: KB-DL-002
title: 反向传播与自动微分
category: 深度学习
subcategory: 网络基础
tags: [反向传播, 自动微分, 链式法则, 计算图, 梯度检查, autograd]
difficulty: 进阶
prerequisites: [KB-DL-001, KB-MATH-003]
related: [KB-CORE-004, KB-DL-003, KB-DL-004, KB-ENG-004]
applicable_tasks: [二分类, 多分类, 回归]
data_types: [结构化表格, 图像, 文本]
api: torch.autograd
updated: 2026-08-02
---

# 反向传播与自动微分

## 一句话定义

反向传播用链式法则从输出层向输入层逐层计算每个参数的梯度，自动微分则是框架自动完成这一过程的机制——它是深度学习能够训练的技术基础。

## 核心原理

### 问题

要更新第一层权重 `W₁`，需要 `∂Loss/∂W₁`。但 `W₁` 离 Loss 隔着好几层。

### 链式法则

```
Loss ← a₃ ← z₃ ← a₂ ← z₂ ← a₁ ← z₁ ← W₁

∂Loss   ∂Loss  ∂a₃   ∂z₃   ∂a₂   ∂z₂   ∂a₁   ∂z₁
───── = ───── ·──── ·──── ·──── ·──── ·──── ·────
 ∂W₁     ∂a₃   ∂z₃   ∂a₂   ∂z₂   ∂a₁   ∂z₁   ∂W₁
```

**"反向传播"的含义**：误差信号从输出层出发向输入层传播，每层顺便算出自己参数的梯度。

**为什么高效**：如果对每个参数独立求导，成本是 O(参数量 × 前向成本)。反向传播复用中间结果，**总成本约等于两次前向传播**，与参数量无关。这是深度学习可行的关键。

### 梯度消失与爆炸的数学根源

上式是多项**连乘**：

| 情形 | 后果 |
|---|---|
| 每项 < 1（如 Sigmoid 导数最大 0.25） | 连乘迅速趋近 0 → **梯度消失**，浅层学不动 |
| 每项 > 1 | 连乘指数放大 → **梯度爆炸**，数值溢出变 NaN |

**解决手段**：
- ReLU（正半轴导数恒为 1）→ 缓解消失（见 KB-DL-003）
- 残差连接（梯度可直接跳过若干层）→ 缓解消失（见 KB-DL-007）
- 批归一化 → 稳定各层输入分布
- 梯度裁剪 → 防止爆炸

### 关键中间层的梯度公式

**Softmax + 交叉熵**（组合后极简洁）：

```
∂L/∂z = (probs - onehot(y)) / n
```

**ReLU**：

```
∂a/∂z = 1 if z > 0 else 0
```

**全连接层**（`z = aW + b`）：

```
∂L/∂W = aᵀ · ∂L/∂z          形状 (d_in, d_out)
∂L/∂b = sum(∂L/∂z, axis=0)   形状 (d_out,)
∂L/∂a = ∂L/∂z · Wᵀ           传给上一层，形状 (batch, d_in)
```

### 自动微分的两种模式

| 模式 | 计算方向 | 成本 | 适用 |
|---|---|---|---|
| **反向模式** | 输出 → 输入 | O(输出数) 次遍历 | **深度学习**（1 个标量损失，百万参数） |
| 前向模式 | 输入 → 输出 | O(输入数) 次遍历 | 输入少输出多的场景 |

深度学习的损失是**一个标量**、参数有**百万个**，因此反向模式效率高出几个数量级。

### PyTorch 的计算图

```
张量.requires_grad=True → 参与运算时自动记录计算图
loss.backward()        → 沿图反向计算梯度，累加到 .grad
optimizer.step()       → 用 .grad 更新参数
optimizer.zero_grad()  → 清零 .grad
```

**动态图（Define-by-Run）**：PyTorch 在每次前向时构建计算图，可以用 Python 的 if/for 控制流，调试友好。

**梯度默认累加**：这是为了支持梯度累积（用多个小 batch 模拟大 batch）。代价是**忘记 `zero_grad()` 会导致梯度错乱**，这是最常见的 PyTorch bug。

### 会断开计算图的操作

| 操作 | 后果 |
|---|---|
| `.item()` | 转为 Python 数值，图断开 |
| `.detach()` | 显式断开（有时是刻意为之） |
| `.numpy()` | 转为 NumPy，图断开 |
| `with torch.no_grad():` | 块内不构建图 |
| 原地操作 `x += 1` | 可能报错"需要的变量已被修改" |

**正确用法**：只在**记录日志**时用 `.item()`，不要在损失计算路径上用。

### 梯度检查

自己实现新层或新损失时，必须验证解析梯度正确性：

```
数值梯度 ≈ [f(x+h) - f(x-h)] / (2h)
相对误差 = |数值 - 解析| / max(|数值| + |解析|, ε)
```

相对误差 < `1e-5` 视为正确（用 float64 时）。

## 数学表述

| 符号 | 含义 |
|---|---|
| `δ^{(l)} = ∂L/∂z^{(l)}` | 第 l 层的误差信号 |
| `⊙` | 逐元素乘（Hadamard 积） |
| `f'` | 激活函数导数 |

**反向传播的递推式**：

```
输出层：  δ^{(L)} = ∂L/∂a^{(L)} ⊙ f'( z^{(L)} )
隐藏层：  δ^{(l)} = ( δ^{(l+1)} W^{(l+1)ᵀ} ) ⊙ f'( z^{(l)} )
参数梯度：∂L/∂W^{(l)} = a^{(l-1)ᵀ} δ^{(l)}
          ∂L/∂b^{(l)} = Σ_batch δ^{(l)}
```

## 关键参数

| 参数 | 作用 | 推荐值 |
|---|---|---|
| 数值梯度步长 `h` | 差分间隔 | 1e-5（float64）；float32 下数值梯度不可靠 |
| 梯度检查阈值 | 判定正确的相对误差上界 | 1e-5 |
| `max_norm`（梯度裁剪） | 梯度范数上限 | 1.0 |
| `retain_graph` | 是否保留计算图 | False（多次 backward 时才需 True） |
| `create_graph` | 是否为梯度再建图 | False（求二阶导时才需要） |

## 适用条件

- 训练任何神经网络（框架自动完成，无需手写）
- 实现自定义层或损失函数时（需手写 backward 并做梯度检查）
- 诊断梯度消失/爆炸
- 理解训练不收敛的根因

## 不适用条件

- **不可导的模型**（决策树、KNN）→ 无梯度概念
- **不可导的操作**（argmax、采样、离散决策）→ 需要 Gumbel-Softmax、REINFORCE 等替代
- **数值梯度不能用于训练** → 每个参数需两次前向，成本 O(n) 倍
- **float32 下数值梯度不可靠** → 舍入误差与截断误差量级相当；梯度检查用 float64

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 忘记 `optimizer.zero_grad()` | 梯度累加，更新完全错乱 | 每次迭代开头清零 |
| 在损失路径上用 `.item()` | 断开计算图，无法 backward | 只在日志记录时用 |
| 验证时不用 `torch.no_grad()` | 构建无用计算图，显存暴涨 | `with torch.no_grad():` |
| 认为梯度消失只与激活函数有关 | 也与深度、初始化、有无残差有关 | 综合排查 |
| 用 float32 做梯度检查 | 数值误差与真实误差同量级 | 用 `torch.float64` |
| 多次 backward 不设 `retain_graph` | 图已释放，报错 | 需要时设 `retain_graph=True` |
| 认为 loss 不降就是反向传播有 bug | 更可能是数据/学习率问题 | 先做"过拟合 10 个样本"测试 |

## 最小代码模板

```python
import numpy as np
import torch
import torch.nn as nn

# ══ 手写两层网络的完整反向传播 ═════════════
class TwoLayerNet:
    """教学实现：彻底理解反向传播在做什么。"""

    def __init__(self, d_in, d_hidden, d_out, seed=42):
        rng = np.random.default_rng(seed)
        self.params = {
            "W1": rng.normal(0, np.sqrt(2.0 / d_in), (d_in, d_hidden)),
            "b1": np.zeros(d_hidden),
            "W2": rng.normal(0, np.sqrt(2.0 / d_hidden), (d_hidden, d_out)),
            "b2": np.zeros(d_out),
        }

    def forward(self, X):
        W1, b1, W2, b2 = (self.params[k] for k in ("W1", "b1", "W2", "b2"))
        z1 = X @ W1 + b1
        a1 = np.maximum(0, z1)                              # ReLU
        z2 = a1 @ W2 + b2
        e = np.exp(z2 - z2.max(axis=1, keepdims=True))      # 数值稳定的 Softmax
        probs = e / e.sum(axis=1, keepdims=True)
        self.cache = (X, z1, a1, probs)
        return probs

    def loss(self, probs, y):
        n = y.shape[0]
        return float(-np.log(probs[np.arange(n), y] + 1e-12).mean())

    def backward(self, y):
        X, z1, a1, probs = self.cache
        n = y.shape[0]

        # ① 输出层：Softmax+CE 的组合梯度极简洁
        dz2 = probs.copy()
        dz2[np.arange(n), y] -= 1
        dz2 /= n                                    # (batch, d_out)

        # ② 第二层参数梯度
        dW2 = a1.T @ dz2                            # (d_hidden, d_out)
        db2 = dz2.sum(axis=0)

        # ③ 误差信号传回隐藏层
        da1 = dz2 @ self.params["W2"].T             # (batch, d_hidden)
        dz1 = da1 * (z1 > 0)                        # ReLU 导数

        # ④ 第一层参数梯度
        dW1 = X.T @ dz1
        db1 = dz1.sum(axis=0)
        return {"W1": dW1, "b1": db1, "W2": dW2, "b2": db2}

# ══ 梯度检查：验证实现是否正确 ═════════════
def gradient_check(net, X, y, param_name, n_check=5, eps=1e-5, tol=1e-5):
    net.forward(X)
    analytic = net.backward(y)[param_name]
    param = net.params[param_name]
    rng = np.random.default_rng(0)

    max_err = 0.0
    for _ in range(n_check):
        idx = tuple(rng.integers(0, s) for s in param.shape)
        old = param[idx]
        param[idx] = old + eps; lp = net.loss(net.forward(X), y)
        param[idx] = old - eps; lm = net.loss(net.forward(X), y)
        param[idx] = old                                  # ★ 必须还原

        numeric = (lp - lm) / (2 * eps)
        a = analytic[idx]
        rel = abs(numeric - a) / max(abs(numeric) + abs(a), 1e-12)
        max_err = max(max_err, rel)
    ok = max_err < tol
    print(f"{param_name}: 最大相对误差 {max_err:.2e} → {'✓ 正确' if ok else '✗ 有 bug'}")
    return ok

rng = np.random.default_rng(0)
net = TwoLayerNet(10, 16, 3)
X_toy, y_toy = rng.standard_normal((20, 10)), rng.integers(0, 3, 20)
for p in ("W1", "b1", "W2", "b2"):
    gradient_check(net, X_toy, y_toy, p)

# ══ PyTorch autograd：一行搞定 ═════════════
x = torch.randn(4, 10, requires_grad=False)
W = torch.randn(10, 3, requires_grad=True)          # ★ 标记需要梯度
b = torch.zeros(3, requires_grad=True)

logits = x @ W + b
loss = nn.CrossEntropyLoss()(logits, torch.randint(0, 3, (4,)))
loss.backward()                                      # 自动反向传播
print(f"\nW.grad 形状 {tuple(W.grad.shape)}，b.grad 形状 {tuple(b.grad.shape)}")

# ══ 梯度累加的坑：演示 zero_grad 的必要性 ══
W.grad = None
for i in range(3):
    l = ((x @ W + b) ** 2).mean()
    l.backward()
    print(f"第 {i+1} 次 backward 后 W.grad 范数 = {W.grad.norm():.4f}  ← 在累加！")
# 正确做法：每次 backward 前 optimizer.zero_grad() 或 W.grad = None

# ══ 用 PyTorch 做梯度检查（float64）════════
def torch_gradcheck(func, inputs):
    """自定义算子必做的验证。"""
    inputs = tuple(t.double().requires_grad_(True) for t in inputs)
    ok = torch.autograd.gradcheck(func, inputs, eps=1e-6, atol=1e-4)
    print(f"gradcheck: {'✓ 通过' if ok else '✗ 失败'}")
    return ok

torch_gradcheck(lambda a, b_: (a @ b_).sum(),
                (torch.randn(3, 4), torch.randn(4, 2)))

# ══ 梯度监控：诊断消失/爆炸 ════════════════
def inspect_gradients(model, threshold_low=1e-6, threshold_high=1e3):
    print(f"\n{'层名':35s} {'梯度范数':>12s}  状态")
    for name, p in model.named_parameters():
        if p.grad is None:
            print(f"{name:35s} {'None':>12s}  ⚠ 未参与计算或未 backward")
            continue
        g = p.grad.norm().item()
        if g < threshold_low:
            status = "⚠ 梯度消失"
        elif g > threshold_high:
            status = "⚠ 梯度爆炸"
        elif np.isnan(g):
            status = "✗ NaN"
        else:
            status = "正常"
        print(f"{name:35s} {g:12.6f}  {status}")
```

## 复杂度

| 过程 | 时间 | 空间 |
|---|---|---|
| 前向传播 | O(参数量) | O(激活值) |
| 反向传播 | **≈ 2× 前向** | O(激活值)（需缓存中间结果） |

**空间是深度学习的主要瓶颈**：反向传播需要保存所有中间激活值。这是显存不足的根因，也是梯度检查点（gradient checkpointing）技术的动机——用时间换空间。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-DL-001 | 反向传播是前向传播的逆过程 |
| 前置 | KB-MATH-003 | 核心是链式法则 |
| 后继 | KB-CORE-004 | 优化器消费反向传播产出的梯度 |
| 相关 | KB-DL-003 | 激活函数导数决定梯度是否消失 |
| 排错 | KB-ENG-004 | 梯度相关问题的诊断 |

## 检索关键词

反向传播, backpropagation, BP, 自动微分, automatic differentiation, autograd, 链式法则, chain rule, 计算图, computational graph, 动态图, define-by-run, 梯度, gradient, 梯度检查, gradient checking, gradcheck, 数值梯度, numerical gradient, zero_grad, backward, detach, no_grad, retain_graph, 梯度消失, vanishing gradient, 梯度爆炸, exploding gradient, 梯度累加, 梯度检查点, gradient checkpointing
