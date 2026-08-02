---
id: KB-CORE-004
title: 梯度下降与优化器
category: 核心概念
subcategory: 优化方法
tags: [梯度下降, SGD, Adam, AdamW, 学习率, 动量, 学习率调度]
difficulty: 中级
prerequisites: [KB-MATH-003, KB-CORE-003]
related: [KB-MATH-004, KB-DL-002, KB-DL-004, KB-ENG-004]
applicable_tasks: [回归, 二分类, 多分类]
data_types: [结构化表格, 图像, 文本]
api: torch.optim.AdamW
updated: 2026-08-02
---

# 梯度下降与优化器

## 一句话定义

梯度下降通过沿损失函数梯度的反方向迭代更新参数来最小化损失，各类优化器则在此基础上加入动量、自适应学习率等机制以加快收敛并提升稳定性。

## 核心原理

### 基本更新式

```
θ ← θ - η · ∇L(θ)
```

三个要素：往哪走（梯度反方向）、走多远（学习率 η）、用多少数据算梯度（批大小）。

### 三种批量策略

| 变体 | 每次更新用的样本数 | 梯度质量 | 速度 | 适用 |
|---|---|---|---|---|
| **批量 BGD** | 全部 n | 精确、平滑 | 慢，内存吃紧 | 小数据集、凸问题 |
| **随机 SGD** | 1 | 噪声大 | 更新频繁 | 在线学习 |
| **小批量 Mini-batch** | 32–512 | 折中 | **可 GPU 并行** | **实践标准** |

**批大小的影响**：
- 大批量 → 梯度估计准、可并行、但泛化有时略差，且需要相应放大学习率
- 小批量 → 噪声大（有一定正则效果）、更新频繁、GPU 利用率低
- 常用 2 的幂次（32/64/128/256），受显存约束

**线性缩放规则（经验）**：批大小放大 k 倍时，学习率也放大约 k 倍，并配合 warmup。

### 优化器演进

| 优化器 | 核心机制 | 解决的问题 | 超参数 |
|---|---|---|---|
| **SGD** | 纯梯度 | — | lr |
| **SGD + Momentum** | 累积历史梯度方向 | 震荡、鞍点卡顿 | lr, momentum(0.9) |
| **Nesterov** | 先按动量前瞻再算梯度 | 动量冲过头 | lr, momentum |
| **AdaGrad** | 按历史梯度平方和缩放 lr | 稀疏特征学习率不适配 | lr |
| **RMSProp** | 指数移动平均替代累加 | AdaGrad 学习率单调衰减到 0 | lr, alpha(0.99) |
| **Adam** | Momentum + RMSProp | 收敛快、鲁棒 | lr, betas(0.9,0.999) |
| **AdamW** | Adam + 解耦权重衰减 | Adam 中 L2 正则实现不正确 | lr, weight_decay |

### 动量的直觉

```
无动量：           有动量：
  ╱╲                 ╱╲
 ╱  ╲  在峡谷中      ╱  ╲   累积速度，
╱    ╲ 来回震荡     ╱    ╲  沿谷底方向加速前进
```

动量把历史更新方向按指数衰减累加，起到两个作用：① 在一致方向上加速；② 在震荡方向上相互抵消。

### AdamW 与 Adam 的关键区别

Adam 中把 L2 正则加进损失时，正则项的梯度会被自适应学习率缩放，导致**权重大的参数反而衰减得少**——与正则化的初衷相反。AdamW 把权重衰减从梯度中解耦，直接作用于参数：

```
Adam：  g ← ∇L + λθ,  然后自适应缩放 g
AdamW： g ← ∇L,       自适应缩放后再单独执行 θ ← θ - ηλθ
```

**结论：需要权重衰减时一律用 AdamW，不要用 Adam + L2。**

### 学习率：最重要的超参数

| 学习率 | 现象 | 损失曲线 |
|---|---|---|
| 过大 | 震荡、发散、变 NaN | 剧烈上下跳动或直接爆炸 |
| 略大 | 快速下降后卡在较高水平 | 早期陡降，然后平台 |
| 合适 | 平稳下降并收敛 | 光滑单调下降 |
| 过小 | 收敛极慢 | 几乎水平的缓降 |

### 学习率调度

| 调度器 | 机制 | 适用 |
|---|---|---|
| **StepLR** | 每 N 轮乘以 γ | 经典 CV 训练 |
| **CosineAnnealingLR** | 按余弦曲线降到 0 | **当前最常用** |
| **ReduceLROnPlateau** | 验证指标不再改善时降低 | 不确定训练轮数时 |
| **OneCycleLR** | 先升后降 | 快速收敛（super-convergence） |
| **Warmup + Cosine** | 先线性升温再余弦下降 | **Transformer / 大模型标配** |

**Warmup 的作用**：训练初期参数随机、梯度方向不可靠，大学习率会破坏初始化。先用小学习率"热身"，再升到目标值。对 Adam 类优化器尤其重要，因为其自适应项在最初几步的估计方差很大。

### 为什么梯度下降前必须标准化

若特征 A 范围 `[0,1]`、特征 B 范围 `[0,100000]`，损失函数的等高线是极扁的椭圆。同一学习率下，B 方向一步跨过最低点、A 方向几乎不动，导致剧烈震荡甚至发散。

**需要标准化**：线性/逻辑回归（梯度版）、SVM、KNN、K-Means、神经网络、PCA
**不需要标准化**：决策树、随机森林、GBDT（只关心特征值的相对顺序）

## 数学表述

| 符号 | 含义 |
|---|---|
| `θₜ` | 第 t 步的参数 |
| `gₜ = ∇L(θₜ)` | 当前梯度 |
| `η` | 学习率 |
| `β₁, β₂` | Adam 的一阶/二阶矩衰减率 |
| `ε` | 防除零常数（1e-8） |
| `λ` | 权重衰减系数 |

**SGD with Momentum**：

```
vₜ = β·vₜ₋₁ + gₜ
θₜ₊₁ = θₜ - η·vₜ
```

**Adam**：

```
mₜ = β₁·mₜ₋₁ + (1-β₁)·gₜ                一阶矩（方向）
vₜ = β₂·vₜ₋₁ + (1-β₂)·gₜ²               二阶矩（尺度）
m̂ₜ = mₜ / (1 - β₁ᵗ),  v̂ₜ = vₜ / (1 - β₂ᵗ)   偏差修正
θₜ₊₁ = θₜ - η · m̂ₜ / (√v̂ₜ + ε)
```

**偏差修正的必要性**：`m₀ = v₀ = 0`，前几步的估计严重偏向 0，除以 `(1-βᵗ)` 修正这一偏差。

**AdamW**：

```
θₜ₊₁ = θₜ - η · ( m̂ₜ / (√v̂ₜ + ε) + λ·θₜ )
```

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `lr` | 步长 | 震荡/发散 | 收敛慢 | AdamW: 1e-3；微调预训练模型: 2e-5；SGD: 1e-2~1e-1 |
| `batch_size` | 每步样本数 | 梯度稳但需更大 lr | 噪声大、GPU 利用率低 | 32/64/128，受显存约束 |
| `momentum` | 历史方向权重 | 更平滑但可能冲过头 | 接近纯 SGD | 0.9 |
| `betas` | Adam 矩衰减 | — | — | (0.9, 0.999)；大模型可用 (0.9, 0.95) |
| `weight_decay` | L2 强度 | 欠拟合 | 过拟合 | 1e-4 ~ 1e-2 |
| `warmup_ratio` | 热身步数占比 | 起步更稳但慢 | 初期可能不稳 | 0.03 ~ 0.1 |
| `max_grad_norm` | 梯度裁剪阈值 | 不起作用 | 训练变慢 | 1.0 |
| `eps` | 防除零 | 削弱自适应 | 数值不稳 | 1e-8（fp16 时用 1e-6） |

## 适用条件

- 训练任何基于梯度的模型（线性模型、神经网络）
- 训练不收敛、震荡、发散时的诊断与调整
- 微调预训练模型（需要显著更小的学习率）

## 不适用条件

- **树模型不使用梯度下降**。决策树、随机森林用贪心分裂；GBDT 虽名为"梯度提升"，但优化的是函数空间而非参数空间，超参数体系完全不同。
- **不要在未标准化的数据上用梯度方法**。
- **二阶方法（牛顿法）不适用于大规模模型**（见 KB-MATH-004）。
- **Adam 并非总优于 SGD**。在一些 CV 任务上，SGD + Momentum + 精心调度的最终泛化性能更好。
- **学习率不能跨任务照搬**。从头训练与微调预训练模型的合理学习率相差约 100 倍。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 忘记 `optimizer.zero_grad()` | PyTorch 梯度默认累加，导致更新错乱 | 每次迭代开头清零 |
| 微调用 1e-3 学习率 | 会破坏预训练权重 | 用 1e-5 ~ 5e-5 |
| 用 Adam + `L2` 惩罚项 | Adam 的自适应缩放使 L2 实现不正确 | 用 AdamW 的 `weight_decay` |
| 损失不降就一直调 lr | 可能是代码 bug 或数据问题 | 先做"过拟合 10 个样本"测试 |
| 认为 lr 越小越安全 | 会卡在平坦区且极慢 | 用 warmup + 调度 |
| 不做梯度裁剪训练 RNN/Transformer | 易梯度爆炸 | `clip_grad_norm_(params, 1.0)` |
| 改了 batch_size 不改 lr | 梯度噪声水平变了 | 按线性缩放规则同步调整 |
| 在 `loss.backward()` 前调用 `.item()` | 断开计算图 | 只在记录日志时用 `.item()` |

## 最小代码模板

```python
import torch
import torch.nn as nn
import numpy as np

# ══ 从零实现：理解优化器在做什么 ═══════════
class SGDMomentum:
    def __init__(self, params_shape, lr=0.01, momentum=0.9):
        self.lr, self.mu = lr, momentum
        self.v = np.zeros(params_shape)

    def step(self, theta, grad):
        self.v = self.mu * self.v + grad
        return theta - self.lr * self.v

class AdamOptimizer:
    def __init__(self, shape, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
        self.lr, self.b1, self.b2, self.eps = lr, b1, b2, eps
        self.m = np.zeros(shape); self.v = np.zeros(shape); self.t = 0

    def step(self, theta, grad):
        self.t += 1
        self.m = self.b1 * self.m + (1 - self.b1) * grad
        self.v = self.b2 * self.v + (1 - self.b2) * grad ** 2
        m_hat = self.m / (1 - self.b1 ** self.t)          # 偏差修正
        v_hat = self.v / (1 - self.b2 ** self.t)
        return theta - self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

# 在一个病态椭圆函数上对比三种优化器
f    = lambda w: 0.5 * (w[0]**2 + 20 * w[1]**2)      # 条件数 20，等高线很扁
grad = lambda w: np.array([w[0], 20 * w[1]])

for name, opt in [("SGD      ", SGDMomentum(2, lr=0.05, momentum=0.0)),
                  ("Momentum ", SGDMomentum(2, lr=0.05, momentum=0.9)),
                  ("Adam     ", AdamOptimizer(2, lr=0.3))]:
    w = np.array([5.0, 5.0])
    for _ in range(100):
        w = opt.step(w, grad(w))
    print(f"{name} 100步后 f(w)={f(w):.6e}  w={np.round(w, 5)}")

# ══ PyTorch 标准配置 ═══════════════════════
model = nn.Sequential(nn.Linear(20, 64), nn.ReLU(), nn.Linear(64, 2))

# 推荐默认：AdamW + 余弦退火 + 梯度裁剪
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
epochs, steps_per_epoch = 30, 100
scheduler = torch.optim.lr_scheduler.OneCycleLR(
    optimizer, max_lr=1e-3, epochs=epochs, steps_per_epoch=steps_per_epoch,
    pct_start=0.1,                    # 前 10% 用于 warmup
)

def train_step(xb, yb, criterion):
    optimizer.zero_grad()                                    # ★ 必须
    loss = criterion(model(xb), yb)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 防梯度爆炸
    optimizer.step()
    scheduler.step()                                          # OneCycle 按 step 调度
    return loss.item()

# ══ 分层学习率：微调预训练模型的标准做法 ═══
def make_layerwise_optimizer(model, base_lr=1e-4, head_lr=1e-3, decay=0.9):
    """越靠近输入的层学习率越小，保护通用特征。"""
    groups, layers = [], list(model.children())
    for i, layer in enumerate(layers[:-1]):
        groups.append({"params": layer.parameters(),
                       "lr": base_lr * (decay ** (len(layers) - i - 1))})
    groups.append({"params": layers[-1].parameters(), "lr": head_lr})
    return torch.optim.AdamW(groups, weight_decay=1e-4)

# ══ 学习率查找器：快速定位合理量级 ═════════
def lr_range_test(model, loader, criterion, start=1e-7, end=1.0, num_iter=100):
    """指数递增学习率，记录损失，取损失下降最快处的 lr 作为上界。"""
    opt = torch.optim.AdamW(model.parameters(), lr=start)
    gamma = (end / start) ** (1 / num_iter)
    lrs, losses = [], []
    it = iter(loader)
    for i in range(num_iter):
        try:    xb, yb = next(it)
        except StopIteration:
            it = iter(loader); xb, yb = next(it)
        opt.zero_grad()
        loss = criterion(model(xb), yb)
        loss.backward(); opt.step()
        lrs.append(opt.param_groups[0]["lr"]); losses.append(loss.item())
        for g in opt.param_groups:
            g["lr"] *= gamma
        if loss.item() > 4 * min(losses):     # 已经发散，提前停止
            break
    best_lr = lrs[int(np.argmin(np.gradient(losses)))] / 10
    print(f"建议学习率量级: {best_lr:.2e}")
    return lrs, losses
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-003 | 梯度的定义与链式法则 |
| 前置 | KB-CORE-003 | 优化器最小化的对象是损失函数 |
| 相关 | KB-MATH-004 | 优化理论背景 |
| 应用 | KB-DL-002 | 反向传播提供梯度，优化器消费梯度 |
| 应用 | KB-DL-004 | 训练技巧中的梯度裁剪、混合精度 |
| 排错 | KB-ENG-004 | 损失 NaN、不收敛的诊断 |

## 检索关键词

梯度下降, gradient descent, SGD, 随机梯度下降, 小批量, mini-batch, 批大小, batch size, 动量, momentum, Nesterov, AdaGrad, RMSProp, Adam, AdamW, 权重衰减, weight decay, 学习率, learning rate, 学习率调度, lr scheduler, 余弦退火, cosine annealing, OneCycle, warmup, 预热, 梯度裁剪, gradient clipping, zero_grad, 优化器, optimizer, 分层学习率, layer-wise lr, 学习率查找, lr finder
