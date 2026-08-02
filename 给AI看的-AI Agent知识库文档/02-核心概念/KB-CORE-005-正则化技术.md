---
id: KB-CORE-005
title: 正则化技术
category: 核心概念
subcategory: 正则化
tags: [正则化, L1正则, L2正则, Dropout, 早停, 过拟合, 权重衰减]
difficulty: 中级
prerequisites: [KB-CORE-002]
related: [KB-CORE-004, KB-DL-004, KB-ALGO-001, KB-CORE-007]
applicable_tasks: [回归, 二分类, 多分类]
data_types: [结构化表格, 图像, 文本]
api: sklearn.linear_model.Ridge
updated: 2026-08-02
---

# 正则化技术

## 一句话定义

正则化通过限制模型的有效复杂度来降低方差、提升泛化，代价是引入一些偏差——本质是用少量训练拟合度换取更好的测试表现。

## 核心原理

### 统一视角

所有正则化手段都在做同一件事：**在"拟合训练数据"之外附加一个偏好，使模型倾向于更简单的解**。

```
minimize   经验风险 L(θ)  +  λ · 复杂度惩罚 R(θ)
```

### L1 与 L2 正则

| | L1（Lasso） | L2（Ridge） |
|---|---|---|
| 惩罚项 | `λΣ\|wⱼ\|` | `λΣwⱼ²` |
| 梯度 | `λ·sign(w)`（常数） | `2λw`（正比于 w） |
| 效果 | **把不重要的权重压到恰好 0** | 权重整体收缩但不为 0 |
| 解的性质 | **稀疏** → 自带特征选择 | 稠密、平滑 |
| 几何形状 | 菱形约束区域（有尖角） | 圆形约束区域 |
| 高相关特征 | 任意选一个，丢弃其余 | 权重在相关特征间平摊 |
| 可导性 | 0 处不可导（需次梯度） | 处处可导 |
| 何时用 | 特征多且怀疑大量无用 | **默认选择**；特征相关性高 |

**L1 为什么产生稀疏解（几何解释）**：L1 的约束区域是菱形，顶点在坐标轴上。损失函数的等高线与约束区域相切时，最可能切在顶点处——而顶点意味着某些坐标为 0。L2 的约束区域是圆形，没有尖角，切点几乎不会落在坐标轴上。

**弹性网络（Elastic Net）**：`λ₁Σ|w| + λ₂Σw²`，兼顾稀疏性与对相关特征的稳定处理。在特征高度相关且需要稀疏时使用。

### 正则化的贝叶斯解释

| 正则项 | 等价的参数先验 |
|---|---|
| L2 | 高斯先验 `w ~ N(0, σ²)` |
| L1 | 拉普拉斯先验 |
| 无正则 | 均匀先验（无偏好） |

**含义**：正则化 = 在最大似然估计上加入"权重应该接近 0"的先验信念，得到最大后验估计（MAP）。

### 深度学习的正则化手段

| 技术 | 机制 | 强度控制 | 注意事项 |
|---|---|---|---|
| **权重衰减** | 惩罚大权重 | `weight_decay` | 用 AdamW 而非 Adam+L2 |
| **Dropout** | 训练时随机置零神经元 | `p` (0.1–0.5) | 推理时自动关闭；与 BN 同用需谨慎 |
| **早停** | 验证指标不再改善即停 | `patience` | **零成本，必做** |
| **数据增强** | 随机变换扩充训练数据 | 变换强度 | **图像任务最有效**；测试集不做随机增强 |
| **批归一化** | 标准化每层输入 | — | 有轻微正则效果，但主要作用是稳定训练 |
| **标签平滑** | 软化硬标签 | `ε` (0.05–0.1) | 会影响概率校准 |
| **权重共享** | 参数复用 | 架构决定 | CNN 的卷积核天然共享 |
| **降低模型规模** | 减少参数量 | 层数/宽度 | 最直接但可能欠拟合 |

### Dropout 的工作机制

```
训练时：以概率 p 随机把神经元输出置 0，剩余的除以 (1-p) 保持期望不变
推理时：全部神经元工作，不做任何丢弃
```

**为什么有效（两种解释）**：
1. **集成视角**：每个 mini-batch 相当于训练一个不同的子网络，推理时相当于对指数级多个子网络做平均
2. **共适应视角**：迫使神经元不能依赖特定的其他神经元，必须学习更鲁棒的特征

**`model.train()` / `model.eval()` 的重要性**：忘记切换到 eval 模式，验证时 Dropout 仍在随机丢弃，会导致验证指标虚低且每次结果不同。

**Dropout 与 BatchNorm 同用的冲突**：Dropout 改变了激活值的方差，而 BN 的 running statistics 是在训练模式下统计的，两者叠加会导致训练/推理行为不一致。**实践建议**：在 BN 之后使用 Dropout，或在有 BN 的网络中降低 Dropout 概率（0.1 左右）甚至不用。

### 早停：性价比最高的正则化

```
损失
 │╲                       ╱ 验证损失（U 形）
 │ ╲                    ╱
 │  ╲______________╱
 │         ↑ 最优点，此处停止
 │           ╲
 │             ╲__________ 训练损失（单调下降）
 └──────────────────────────► epoch
```

**实现要点**：
- 监控**验证**指标而非训练指标
- 保存最佳权重，训练结束后恢复（不是用最后一轮的权重）
- `patience` 不宜过小，验证指标有噪声，短暂不改善是正常的

### 不同正则化的适用场景

| 场景 | 首选正则化 |
|---|---|
| 线性模型 + 特征多 | L1 或 Elastic Net |
| 线性模型 + 特征相关 | L2 |
| 树模型 | `max_depth`、`min_samples_leaf`、`min_child_weight` |
| GBDT | 早停 + 学习率缩小 + 行列采样 |
| 图像神经网络 | **数据增强** + 权重衰减 + 早停 |
| 文本预训练模型微调 | 早停 + 小学习率 + 少轮次（2–4 轮） |
| 数据极少 | 迁移学习 + 强正则 + 简化模型 |

## 数学表述

| 符号 | 含义 |
|---|---|
| `λ`, `alpha` | 正则化强度 |
| `C` | sklearn 中正则强度的**倒数**（C 越小正则越强） |
| `p` | Dropout 保留/丢弃概率 |
| `ρ` | Elastic Net 的 L1 占比 |

**岭回归的解析解**：

```
w = (XᵀX + λI)⁻¹ Xᵀ y
```

`λI` 的加入保证矩阵可逆，这也是 L2 正则在数值上稳定病态问题的原因。

**约束形式（拉格朗日对偶）**：

```
min L(w)  s.t. ‖w‖₂² ≤ C     ⟺     min L(w) + λ‖w‖₂²
```

λ 与 C 一一对应，λ 增大等价于 C 缩小——约束区域变小，模型被限制得更严。

**Dropout 的期望等价**（inverted dropout）：

```
训练：  a' = a · mask / (1-p),  mask ~ Bernoulli(1-p)
推理：  a' = a
E[a'] 在训练与推理时相同
```

## 关键参数

| 参数 | 库/模型 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|---|
| `alpha` | Ridge/Lasso | 正则强度 | 欠拟合 | 过拟合 | 对数网格 1e-4 ~ 1e2 |
| `C` | LogisticRegression/SVM | 正则强度**倒数** | 过拟合 | 欠拟合 | 对数网格 1e-3 ~ 1e3 |
| `l1_ratio` | ElasticNet | L1 占比 | 更稀疏 | 更接近 L2 | 0.1 ~ 0.9 |
| `weight_decay` | AdamW | L2 强度 | 欠拟合 | 过拟合 | 1e-4 ~ 1e-2 |
| `p` | Dropout | 丢弃概率 | 更强正则，可能欠拟合 | 效果弱 | 0.1（有BN）~ 0.5（全连接大网络） |
| `patience` | 早停 | 容忍轮数 | 训练更久 | 可能过早停止 | 5 ~ 10 |
| `label_smoothing` | CrossEntropyLoss | 标签软化 | 概率更平滑 | 接近硬标签 | 0.1 |
| `min_samples_leaf` | 树模型 | 叶节点最小样本 | 树更简单 | 树更复杂 | 1 ~ 50 |

**注意 `alpha` 与 `C` 的方向相反**——这是 sklearn 中的高频混淆点。

## 适用条件

- 诊断为高方差/过拟合时（见 KB-CORE-002）
- 特征数接近或超过样本数
- 需要特征选择（用 L1）
- 训练数据有噪声标签
- 深度模型在小数据集上训练

## 不适用条件

- **欠拟合时加正则只会更糟**。先确认是过拟合再用。
- **正则化不能替代数据**。数据量根本不足时，正则只能缓解不能解决；优先考虑数据增强或迁移学习。
- **L1 在特征高度相关时不稳定**。会随机选择其中一个，不同随机种子结果差异大；这种情况用 L2 或 Elastic Net。
- **Dropout 对卷积层效果有限**。卷积层参数共享本身有正则效果，通常在全连接层用 Dropout，卷积层用 DropBlock 或直接不用。
- **正则化不解决数据泄漏、标签错误、分布漂移**。这些是不同性质的问题。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 混淆 `alpha` 与 `C` 的方向 | `C = 1/alpha`，方向相反 | 明确所用库的约定 |
| 不标准化就用 L1/L2 | 惩罚项对不同量纲的特征不公平 | **先标准化再正则**（正则化必须配合标准化） |
| 用 Adam + L2 惩罚项 | Adam 的自适应缩放使 L2 失效 | 用 AdamW 的 `weight_decay` |
| 验证时忘记 `model.eval()` | Dropout 仍在丢弃，指标虚低且不稳定 | 训练/验证严格切换模式 |
| 早停用训练损失判断 | 训练损失单调下降，永远不会触发 | 监控验证指标 |
| 早停后用最后一轮权重 | 最后几轮已经开始过拟合 | 保存并恢复最佳权重 |
| 对测试集做数据增强 | 评估不稳定且通常偏低 | 测试集只做确定性变换 |
| 正则强度靠感觉设 | 最优值随数据变化数量级 | 用对数网格交叉验证搜索 |

## 最小代码模板

```python
import numpy as np
from sklearn.linear_model import Ridge, Lasso, ElasticNet, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV

# ══ L1 vs L2：稀疏性对比 ═══════════════════
rng = np.random.default_rng(0)
n, d = 200, 50
X = rng.standard_normal((n, d))
w_true = np.zeros(d); w_true[:5] = [3, -2, 1.5, 2.5, -1]   # 只有 5 个真实有效特征
y = X @ w_true + rng.normal(0, 0.5, n)

for name, model in [("Ridge  (L2)", Ridge(alpha=1.0)),
                    ("Lasso  (L1)", Lasso(alpha=0.1)),
                    ("Elastic    ", ElasticNet(alpha=0.1, l1_ratio=0.7))]:
    # ★ 正则化必须配合标准化
    pipe = make_pipeline(StandardScaler(), model).fit(X, y)
    coef = pipe[-1].coef_
    n_zero = int(np.sum(np.abs(coef) < 1e-6))
    top5_err = np.abs(coef[:5] - w_true[:5]).mean()
    print(f"{name} | 零权重 {n_zero:2d}/{d} | 前5个权重误差 {top5_err:.3f}")
# Lasso 把 40+ 个无关权重压到 0，实现了自动特征选择

# ══ 正则强度搜索：必须用对数网格 ═══════════
param_grid = {"ridge__alpha": np.logspace(-4, 3, 20)}
search = GridSearchCV(
    make_pipeline(StandardScaler(), Ridge()),
    param_grid, cv=5, scoring="neg_mean_squared_error", n_jobs=-1)
search.fit(X, y)
print(f"\n最优 alpha = {search.best_params_['ridge__alpha']:.4f}")

# ══ 注意 C 与 alpha 方向相反 ═══════════════
# LogisticRegression 用 C = 1/alpha
for C in (0.01, 1.0, 100.0):
    clf = make_pipeline(StandardScaler(),
                        LogisticRegression(C=C, max_iter=1000, penalty="l2"))
    clf.fit(X, (y > 0).astype(int))
    norm = np.linalg.norm(clf[-1].coef_)
    print(f"C={C:6.2f} (正则{'强' if C < 1 else '弱'}) → 权重范数 {norm:.3f}")

# ══ PyTorch：早停 + Dropout + 权重衰减 ═════
import torch, torch.nn as nn

class EarlyStopping:
    """监控验证指标，保存并恢复最佳权重。"""
    def __init__(self, patience=7, min_delta=1e-4, mode="min"):
        self.patience, self.min_delta, self.mode = patience, min_delta, mode
        self.best = float("inf") if mode == "min" else -float("inf")
        self.counter, self.best_state, self.stop = 0, None, False

    def __call__(self, score, model):
        improved = (score < self.best - self.min_delta) if self.mode == "min" \
                   else (score > self.best + self.min_delta)
        if improved:
            self.best = score
            self.best_state = {k: v.detach().cpu().clone()
                               for k, v in model.state_dict().items()}
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.stop = True
        return self.stop

    def restore(self, model):
        if self.best_state is not None:
            model.load_state_dict(self.best_state)      # ★ 恢复最佳而非最后

model = nn.Sequential(
    nn.Linear(50, 128), nn.BatchNorm1d(128), nn.ReLU(),
    nn.Dropout(0.2),                    # 有 BN 时用较小的 p
    nn.Linear(128, 64), nn.ReLU(),
    nn.Dropout(0.3),
    nn.Linear(64, 2),
)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)  # ★ AdamW
stopper = EarlyStopping(patience=7)

# 训练循环片段（示意）
# for epoch in range(epochs):
#     model.train();  ... 训练 ...
#     model.eval()                                   # ★ 关闭 Dropout
#     with torch.no_grad(): val_loss = evaluate(...)
#     if stopper(val_loss, model): break
# stopper.restore(model)
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-CORE-002 | 正则化是对抗高方差的手段 |
| 相关 | KB-CORE-004 | AdamW 的 weight_decay 是 L2 的正确实现 |
| 相关 | KB-CORE-007 | 正则化前必须先标准化 |
| 应用 | KB-ALGO-001 | Ridge/Lasso 是带正则的线性回归 |
| 应用 | KB-ALGO-008 | GBDT 的早停与行列采样 |
| 应用 | KB-DL-004 | 深度学习的完整正则化工具箱 |

## 检索关键词

正则化, regularization, L1正则, L1 regularization, Lasso, L2正则, Ridge, 岭回归, 弹性网络, elastic net, 权重衰减, weight decay, 稀疏解, sparsity, Dropout, 随机失活, 早停, early stopping, 数据增强, data augmentation, 标签平滑, label smoothing, 批归一化, batch normalization, alpha, C参数, 过拟合, 最大后验, MAP
