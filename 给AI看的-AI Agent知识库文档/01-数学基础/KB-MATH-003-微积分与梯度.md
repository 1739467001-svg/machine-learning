---
id: KB-MATH-003
title: 微积分与梯度
category: 数学基础
subcategory: 微积分
tags: [导数, 梯度, 链式法则, 梯度下降, 反向传播, 数学基础]
difficulty: 入门
prerequisites: [KB-MATH-001]
related: [KB-MATH-004, KB-CORE-004, KB-DL-002]
applicable_tasks: [回归, 二分类, 多分类]
data_types: [结构化表格, 图像, 文本]
api: numpy.gradient
updated: 2026-08-02
---

# 微积分与梯度

## 一句话定义

导数描述函数的变化率，梯度是多元函数各方向变化率组成的向量，指向函数值增长最快的方向——机器学习正是靠沿梯度反方向移动来最小化损失。

## 核心原理

### 导数 = 变化率 = 切线斜率

```
f'(x) = lim(h→0) [f(x+h) - f(x)] / h
```

**实践含义**：`f'(x) > 0` 表示 x 增大时函数值增大；`f'(x) < 0` 反之；`f'(x) = 0` 是驻点（可能是极小、极大或鞍点）。

### 梯度：多元函数的导数

对 `f(w₁, w₂, ..., wₙ)`，梯度是各偏导组成的向量：

```
∇f = [ ∂f/∂w₁, ∂f/∂w₂, ..., ∂f/∂wₙ ]
```

**两个关键性质**（机器学习优化的全部依据）：
1. 梯度方向是函数值**增长最快**的方向
2. 梯度的模长表示增长的**陡峭程度**

因此要最小化损失，沿 `-∇f` 方向移动：

```
w ← w - η · ∇f(w)          η 为学习率
```

### 链式法则：反向传播的数学核心

```
复合函数： y = f(g(x))
导数：     dy/dx = (dy/dg) · (dg/dx)
```

多层情形：

```
Loss ← a₃ ← z₃ ← a₂ ← z₂ ← a₁ ← z₁ ← W₁

∂Loss/∂W₁ = (∂Loss/∂a₃)(∂a₃/∂z₃)(∂z₃/∂a₂)(∂a₂/∂z₂)(∂z₂/∂a₁)(∂a₁/∂z₁)(∂z₁/∂W₁)
```

**梯度消失的数学根源**：上式是多项连乘。若每一项都小于 1（例如 Sigmoid 的导数最大仅 0.25），层数一多乘积就迅速趋近 0，浅层几乎收不到梯度。这就是深层网络必须用 ReLU（导数为 1）和残差连接的原因（见 KB-DL-003、KB-DL-007）。

**梯度爆炸**同理：若各项大于 1，连乘会指数放大，导致数值溢出（见 KB-DL-004）。

### 常用导数速查

| 函数 | 导数 | ML 中的位置 |
|---|---|---|
| `xⁿ` | `n·x^(n-1)` | 多项式特征 |
| `eˣ` | `eˣ` | Softmax、指数族 |
| `ln x` | `1/x` | 对数似然、交叉熵 |
| `σ(x)` Sigmoid | `σ(x)(1-σ(x))` | 逻辑回归；**最大值 0.25** → 梯度消失 |
| `tanh(x)` | `1 - tanh²(x)` | RNN；最大值 1 |
| `ReLU(x)` | `1 (x>0), 0 (x≤0)` | 隐藏层；**正半轴导数恒为 1** → 缓解梯度消失 |
| `‖w‖₂²` | `2w` | L2 正则项的梯度 |
| `‖w‖₁` | `sign(w)` | L1 正则项的（次）梯度 |

### 几个关键损失函数的梯度

```
MSE:         L = (1/n)Σ(y - ŷ)²,   ŷ = Xw + b
             ∂L/∂w = -(2/n) Xᵀ(y - ŷ)

逻辑回归 + 交叉熵：  ŷ = σ(Xw + b)
             ∂L/∂w = (1/n) Xᵀ(ŷ - y)

Softmax + 交叉熵：
             ∂L/∂z = (probs - onehot(y)) / n
```

**注意后两个的形式极其简洁**——这不是巧合。Sigmoid/Softmax 与交叉熵配对时，指数与对数相互抵消，梯度化简为"预测值减真实值"。这是它们被选作标准配对的关键原因（见 KB-CORE-003）。

### 数值梯度：验证解析梯度的手段

```
f'(x) ≈ [f(x+h) - f(x-h)] / (2h)        中心差分，误差 O(h²)
```

用途：**梯度检查**。自己实现新层或新损失函数时，用数值梯度验证解析梯度，相对误差应小于 `1e-5`（见 KB-DL-002）。

## 数学表述

| 符号 | 含义 |
|---|---|
| `f'(x)`, `df/dx` | 一元函数导数 |
| `∂f/∂wᵢ` | 对 wᵢ 的偏导数 |
| `∇f`, `grad f` | 梯度向量 |
| `∇²f`, `H` | 海森矩阵（二阶偏导矩阵） |
| `η`, `lr`, `α` | 学习率 |
| `J` | 雅可比矩阵 |

泰勒一阶展开（梯度下降的理论依据）：

```
f(w + Δw) ≈ f(w) + ∇f(w)ᵀ Δw
```

取 `Δw = -η∇f(w)` 得 `f(w+Δw) ≈ f(w) - η‖∇f(w)‖² ≤ f(w)`，即只要 η 足够小，每步必然使损失下降。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| 学习率 η | 每步移动的距离 | 震荡、发散、损失变 NaN | 收敛极慢 | 1e-3（Adam 起点）；1e-2~1e-1（SGD） |
| 数值梯度步长 h | 差分的间隔 | 截断误差大 | 浮点舍入误差大 | 1e-5（float64） |
| 梯度裁剪阈值 | 梯度范数上限 | 起不到作用 | 训练变慢 | 1.0（经验值） |

## 适用条件

- 理解任何基于梯度的优化（线性回归、逻辑回归、全部神经网络）
- 诊断训练不收敛、损失震荡、梯度消失/爆炸
- 自己实现自定义层或损失函数并做梯度检查
- 理解正则化项如何影响参数更新

## 不适用条件

- **入门不需要掌握积分、级数、多重积分**。机器学习入门用到的几乎全是微分。
- **不需要手推所有梯度公式**。现代框架（PyTorch/TensorFlow）自动微分，手推只在实现自定义算子时需要。
- **二阶方法（牛顿法、L-BFGS）在深度学习中很少用**。海森矩阵是 O(n²) 存储、O(n³) 求逆，参数上百万时不可行。
- **梯度信息对非可微模型无意义**。决策树、KNN、随机森林不通过梯度训练。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 梯度为 0 就是找到最小值 | 也可能是极大值或鞍点 | 高维空间中鞍点远多于局部极小；用动量类优化器逃离 |
| 学习率越小越安全 | 过小会导致训练极慢甚至卡在平坦区 | 用学习率调度：warmup + 衰减 |
| 损失不下降就是学习率问题 | 也可能是代码 bug、数据问题、标签错位 | 先做"过拟合 10 个样本"测试（见 KB-ENG-004） |
| 梯度消失只与激活函数有关 | 也与权重初始化、网络深度、是否有残差连接有关 | 综合排查 |
| 数值梯度可以替代解析梯度做训练 | 每个参数要算两次前向，成本是 O(n) 倍 | 数值梯度只用于验证 |

## 最小代码模板

```python
import numpy as np

# ── 数值梯度：通用实现 ────────────────────
def numerical_gradient(f, x, h=1e-5):
    """中心差分计算梯度，x 为 ndarray。"""
    grad = np.zeros_like(x, dtype=float)
    it = np.nditer(x, flags=["multi_index"], op_flags=["readwrite"])
    while not it.finished:
        idx = it.multi_index
        old = x[idx]
        x[idx] = old + h; fp = f(x)
        x[idx] = old - h; fm = f(x)
        x[idx] = old                       # 必须还原
        grad[idx] = (fp - fm) / (2 * h)
        it.iternext()
    return grad

# ── 梯度下降：机器学习最核心的循环 ────────
def gradient_descent(grad_f, x0, lr=0.1, n_steps=100, tol=1e-8):
    x = np.array(x0, dtype=float)
    history = [x.copy()]
    for _ in range(n_steps):
        g = grad_f(x)
        if np.linalg.norm(g) < tol:        # 收敛判据
            break
        x -= lr * g
        history.append(x.copy())
    return x, np.array(history)

f     = lambda w: (w[0] - 3)**2 + (w[1] + 1)**2 + 2
grad  = lambda w: np.array([2*(w[0] - 3), 2*(w[1] + 1)])
best, hist = gradient_descent(grad, [10.0, 10.0], lr=0.1, n_steps=200)
print(f"最优点 {best}  真实最优 [3, -1]  迭代 {len(hist)} 步")

# ── 学习率的三种典型行为 ──────────────────
for lr in (0.01, 0.1, 1.01):
    x, h = gradient_descent(grad, [10.0, 10.0], lr=lr, n_steps=50)
    losses = [f(p) for p in h]
    status = ("发散" if losses[-1] > losses[0] else
              "收敛慢" if losses[-1] > 2.01 else "正常收敛")
    print(f"lr={lr:5.2f}  末损失={losses[-1]:12.4f}  {status}")

# ── 梯度检查：验证解析梯度实现是否正确 ────
def gradient_check(f, analytic_grad_fn, x, tol=1e-5):
    numeric = numerical_gradient(f, x.copy())
    analytic = analytic_grad_fn(x)
    rel_err = np.abs(numeric - analytic) / np.maximum(
        np.abs(numeric) + np.abs(analytic), 1e-12)
    ok = rel_err.max() < tol
    print(f"最大相对误差 {rel_err.max():.2e} → {'✓ 正确' if ok else '✗ 有 bug'}")
    return ok

gradient_check(f, grad, np.array([1.5, -2.0]))
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-001 | 梯度是向量，需要向量概念 |
| 后继 | KB-MATH-004 | 最优化研究如何更高效地利用梯度 |
| 应用 | KB-CORE-004 | 梯度下降及其变体（SGD/Adam）的基础 |
| 应用 | KB-DL-002 | 反向传播是链式法则在计算图上的系统应用 |
| 应用 | KB-DL-003 | 激活函数的导数决定梯度是否消失 |

## 检索关键词

微积分, calculus, 导数, derivative, 偏导数, partial derivative, 梯度, gradient, 链式法则, chain rule, 梯度下降, gradient descent, 学习率, learning rate, 数值梯度, numerical gradient, 梯度检查, gradient checking, 梯度消失, vanishing gradient, 梯度爆炸, exploding gradient, 鞍点, saddle point, 泰勒展开, taylor expansion, 海森矩阵, hessian
