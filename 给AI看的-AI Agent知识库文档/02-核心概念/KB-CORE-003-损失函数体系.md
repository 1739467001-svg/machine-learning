---
id: KB-CORE-003
title: 损失函数体系
category: 核心概念
subcategory: 目标函数
tags: [损失函数, 交叉熵, MSE, Huber损失, Focal Loss, 类别不平衡]
difficulty: 中级
prerequisites: [KB-MATH-005, KB-CORE-001]
related: [KB-CORE-004, KB-CORE-006, KB-ALGO-002, KB-DL-003]
applicable_tasks: [二分类, 多分类, 多标签分类, 回归]
data_types: [结构化表格, 图像, 文本]
api: torch.nn.CrossEntropyLoss
updated: 2026-08-02
---

# 损失函数体系

## 一句话定义

损失函数把"预测错得有多离谱"翻译成一个可求导的数字，训练过程就是最小化它——选错损失函数等于让模型优化错误的目标。

## 核心原理

### 损失函数的三个要求

1. **能反映业务上的"错误代价"** —— 否则优化方向与业务目标脱节
2. **可导（或次可导）** —— 梯度方法需要
3. **数值稳定** —— 不产生 `inf` 或 `NaN`

### 回归任务的损失

| 损失 | 公式 | 对异常值 | 梯度特性 | 何时用 |
|---|---|---|---|---|
| **MSE / L2** | `mean((y-ŷ)²)` | **敏感**（平方放大） | 误差大时梯度大，收敛快 | 无明显异常值；默认选择 |
| **MAE / L1** | `mean(\|y-ŷ\|)` | 稳健 | 梯度恒定，接近最优时收敛慢 | 有异常值 |
| **Huber** | 小误差用 MSE，大误差用 MAE | 稳健 | 兼顾两者 | **有异常值时的推荐** |
| **Log-Cosh** | `mean(log(cosh(y-ŷ)))` | 稳健 | 处处二阶可导 | Huber 的平滑替代 |
| **分位数损失** | 非对称加权绝对误差 | 稳健 | — | 需要预测区间时 |

**MSE 与 MAE 的深层区别**：MSE 的最优解是**条件均值**，MAE 的最优解是**条件中位数**。若业务关心"典型情况"而非"平均情况"，MAE 更合适。

### 分类任务的损失

| 损失 | 适用 | 说明 |
|---|---|---|
| **二元交叉熵 BCE** | 二分类、多标签 | 配 Sigmoid |
| **分类交叉熵 CE** | 多分类（互斥） | 配 Softmax |
| **带权交叉熵** | 类别不平衡 | 给少数类更大权重 |
| **Focal Loss** | 极端不平衡（如目标检测） | 降低易分样本的权重 |
| **标签平滑 CE** | 防止过度自信 | 硬标签软化为 `1-ε` 与 `ε/(K-1)` |
| **铰链损失 Hinge** | SVM | 最大化间隔，不输出概率 |

### 为什么分类不用 MSE

三个原因，按重要性排序：

**① 非凸性**：Sigmoid + MSE 的组合关于参数是非凸的，存在多个局部极小；Sigmoid + 交叉熵是凸的。

**② 梯度消失**：

```
MSE + Sigmoid：  ∂L/∂z = (ŷ - y) · σ'(z) = (ŷ - y) · ŷ(1-ŷ)
```

当预测严重错误时（如 y=1 但 ŷ≈0），`ŷ(1-ŷ) ≈ 0`，**梯度趋近于 0，模型学不动**。这是最反直觉也最致命的问题：错得越离谱，学得越慢。

```
交叉熵 + Sigmoid：  ∂L/∂z = ŷ - y
```

`σ'(z)` 被约掉了，梯度直接正比于误差。**错得越多，梯度越大**。

**③ 概率解释**：交叉熵由伯努利分布的最大似然估计推出（见 KB-MATH-002），有明确的概率意义。

### 损失函数与概率假设的对应

| 假设的噪声/标签分布 | MLE 推出的损失 |
|---|---|
| 高斯分布 | MSE |
| 拉普拉斯分布 | MAE |
| 伯努利分布 | 二元交叉熵 |
| 多项分布 | 分类交叉熵 |
| 泊松分布 | 泊松损失（计数数据） |

**实践含义**：选损失函数本质上是在对数据做分布假设。计数型标签（点击数、访问量）用泊松损失往往优于 MSE。

### 处理类别不平衡的损失

**方案一：类别权重**

```
L = -(1/n) Σᵢ wᵧᵢ [ yᵢ log ŷᵢ + (1-yᵢ) log(1-ŷᵢ) ]
```

常用 `w_c = n / (K · n_c)`（sklearn 的 `class_weight="balanced"`）。

**方案二：Focal Loss**

```
FL(pₜ) = -αₜ (1 - pₜ)^γ log(pₜ)
```

`(1-pₜ)^γ` 是调制因子：已经分对的样本（pₜ 接近 1）权重被压到接近 0，训练焦点转移到难分样本。`γ=2` 是常用值。

**适用边界**：Focal Loss 在**极端不平衡且存在大量易分负样本**时收益最大（如目标检测中背景框远多于目标框）。在中度不平衡（1:10 以内）的表格数据上，简单的 class_weight 通常已足够，Focal Loss 反而引入额外超参。

### 标签平滑

```
硬标签 [0, 1, 0]  →  软标签 [ε/2, 1-ε, ε/2]     ε 常取 0.1
```

**作用**：防止模型对训练标签过度自信，提升校准度与泛化。**注意**：会使输出概率不再是良好校准的后验概率，若下游需要精确概率（如期望收益计算），需谨慎使用。

## 数学表述

| 符号 | 含义 |
|---|---|
| `y` | 真实标签 |
| `ŷ` | 模型预测（概率或数值） |
| `z` | 未经激活的输出（logits） |
| `n` | 样本数 |
| `K` | 类别数 |
| `δ` | Huber 损失的阈值 |
| `γ` | Focal Loss 的聚焦参数 |

**Huber 损失**：

```
         ⎧ ½(y-ŷ)²                 若 |y-ŷ| ≤ δ
L_δ =    ⎨
         ⎩ δ|y-ŷ| - ½δ²           否则
```

**多分类交叉熵**：

```
L = -(1/n) Σᵢ log( exp(z_{i,yᵢ}) / Σ_c exp(z_{i,c}) )
```

**数值稳定实现**（LogSumExp 技巧）：

```
log Σ exp(zᵢ) = m + log Σ exp(zᵢ - m),    m = max(zᵢ)
```

减去最大值防止 `exp` 上溢。PyTorch 的 `CrossEntropyLoss` 内部已实现，因此**它接受 logits 而非概率，输出层不要再加 Softmax**。

## 关键参数

| 参数 | 所属损失 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|---|
| `δ` | Huber | MSE/MAE 切换阈值 | 接近 MSE | 接近 MAE | 1.0；或设为残差的 IQR |
| `γ` | Focal | 对易分样本的抑制强度 | 更聚焦难样本 | 退化为普通 CE | 2.0 |
| `α` | Focal | 类别权重 | — | — | 0.25（正样本稀少时） |
| `ε` | 标签平滑 | 软化程度 | 更平滑，可能欠拟合 | 接近硬标签 | 0.1 |
| `class_weight` | 加权 CE | 类别权重 | 少数类影响更大 | — | `"balanced"` 起步 |
| `pos_weight` | BCE | 正类权重 | — | — | `n_neg / n_pos` |

## 适用条件

- 任务与标准分类/回归不同，需要自定义优化目标
- 存在类别不平衡需要在损失层面处理
- 数据中有异常值，MSE 被极端样本主导
- 需要预测区间而非点估计（分位数损失）

## 不适用条件

- **不要在损失函数层面解决所有问题**。类别不平衡优先尝试调整决策阈值（零成本），再考虑改损失。
- **Focal Loss 不是万能药**。中度不平衡时收益有限且增加两个超参数。
- **自定义损失前先确认梯度可导且数值稳定**。不可导点、除零、`log(0)` 是 NaN 的主要来源。
- **损失值本身不能跨任务比较**。交叉熵 0.3 在二分类和千分类中含义完全不同。
- **训练损失不是业务指标**。最终决策应基于业务指标（见 KB-CORE-006）。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 分类任务用 MSE | 非凸 + 梯度消失 | 用交叉熵 |
| 在 `CrossEntropyLoss` 前加 Softmax | 内部已含 LogSoftmax，重复计算导致梯度错误 | 直接传 logits |
| 多标签分类用 Softmax | Softmax 强制类别互斥 | 用 Sigmoid + BCE |
| 自己实现 `log(p)` 不加保护 | `p=0` 时得 `-inf`，反传变 NaN | 加 `eps` 或用框架内置实现 |
| 用损失值判断模型好坏 | 损失与业务指标未必单调对应 | 看 F1/AUC/业务指标 |
| 长尾回归直接用 MSE | 大值样本主导梯度 | 对标签做 `log1p` 变换 |
| 类别权重设得极端（如 1:1000） | 训练不稳定，大量假阳性 | 从 `balanced` 起步，配合阈值调优 |

## 最小代码模板

```python
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ══ 回归损失对比：异常值的影响 ═════════════
def compare_regression_losses(y_true, y_pred, delta=1.0):
    err = y_true - y_pred
    mse = np.mean(err ** 2)
    mae = np.mean(np.abs(err))
    huber = np.mean(np.where(np.abs(err) <= delta,
                             0.5 * err ** 2,
                             delta * np.abs(err) - 0.5 * delta ** 2))
    return {"MSE": mse, "MAE": mae, "Huber": huber}

rng = np.random.default_rng(0)
y = rng.normal(0, 1, 100)
pred = y + rng.normal(0, 0.3, 100)
print("无异常值:", {k: round(v, 4) for k, v in compare_regression_losses(y, pred).items()})
pred_out = pred.copy(); pred_out[0] += 50            # 注入一个异常预测
print("有异常值:", {k: round(v, 4) for k, v in compare_regression_losses(y, pred_out).items()})
# MSE 被单个异常值放大 20 倍以上，MAE/Huber 基本不变

# ══ 分类：为什么 MSE 会梯度消失 ════════════
z = np.linspace(-8, 8, 9)
sig = 1 / (1 + np.exp(-z))
y_true = 1.0
grad_mse = (sig - y_true) * sig * (1 - sig)          # MSE + Sigmoid
grad_ce = sig - y_true                                # CE + Sigmoid
print("\nlogit  预测   MSE梯度      CE梯度")
for i in range(len(z)):
    print(f"{z[i]:+5.1f}  {sig[i]:.4f}  {grad_mse[i]:+.6f}   {grad_ce[i]:+.6f}")
# z=-8（严重错误）时 MSE 梯度 ≈ 0，CE 梯度 ≈ -1

# ══ Focal Loss 实现 ═══════════════════════
class FocalLoss(nn.Module):
    """极端类别不平衡时使用。gamma 抑制易分样本，alpha 平衡正负类。"""
    def __init__(self, alpha=0.25, gamma=2.0, reduction="mean"):
        super().__init__()
        self.alpha, self.gamma, self.reduction = alpha, gamma, reduction

    def forward(self, logits, targets):
        # 用 with_logits 版本保证数值稳定
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        p = torch.sigmoid(logits)
        p_t = p * targets + (1 - p) * (1 - targets)       # 对正确类别的预测概率
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * (1 - p_t).pow(self.gamma) * bce
        return loss.mean() if self.reduction == "mean" else loss.sum()

# ══ 类别不平衡：三种处理方式 ═══════════════
n_pos, n_neg = 50, 4950
# ① BCE 的 pos_weight
pos_weight = torch.tensor([n_neg / n_pos])
criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
# ② 多分类的 weight
weights = torch.tensor([1.0, n_neg / n_pos])
criterion_ce = nn.CrossEntropyLoss(weight=weights)
# ③ 标签平滑（PyTorch 1.10+ 内置）
criterion_ls = nn.CrossEntropyLoss(label_smoothing=0.1)

# ══ 常见错误示范 ══════════════════════════
logits = torch.randn(8, 3)
labels = torch.randint(0, 3, (8,))
loss_ok = nn.CrossEntropyLoss()(logits, labels)              # ✅ 直接传 logits
# loss_bad = nn.CrossEntropyLoss()(F.softmax(logits, -1), labels)  # ❌ 重复 softmax
print(f"\n正确用法 loss = {loss_ok.item():.4f}")
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-005 | 交叉熵定义来自信息论 |
| 前置 | KB-MATH-002 | 损失函数由最大似然估计推出 |
| 后继 | KB-CORE-004 | 优化器最小化损失函数 |
| 相关 | KB-CORE-006 | 损失是优化目标，指标是评估目标，二者不同 |
| 应用 | KB-ALGO-002 | 逻辑回归使用交叉熵 |
| 应用 | KB-ALGO-005 | SVM 使用铰链损失 |
| 应用 | KB-DL-003 | 激活函数与损失函数需配对使用 |

## 检索关键词

损失函数, loss function, 代价函数, cost function, 目标函数, objective, 均方误差, MSE, 平均绝对误差, MAE, Huber损失, huber loss, 交叉熵, cross entropy, 二元交叉熵, BCE, 对数损失, log loss, Focal Loss, 焦点损失, 标签平滑, label smoothing, 铰链损失, hinge loss, 分位数损失, quantile loss, 类别权重, class weight, pos_weight, 梯度消失, 数值稳定, logsumexp
