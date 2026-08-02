---
id: KB-MATH-005
title: 信息论基础
category: 数学基础
subcategory: 信息论
tags: [熵, 交叉熵, KL散度, 互信息, 信息增益, 损失函数]
difficulty: 中级
prerequisites: [KB-MATH-002]
related: [KB-CORE-003, KB-ALGO-006, KB-NLP-003]
applicable_tasks: [二分类, 多分类, 特征重要性分析]
data_types: [结构化表格, 文本]
api: scipy.stats.entropy
updated: 2026-08-02
---

# 信息论基础

## 一句话定义

信息论用"惊讶程度"量化信息，为分类损失函数（交叉熵）、决策树分裂准则（信息增益）和特征筛选（互信息）提供了统一的数学基础。

## 核心原理

### 自信息：一件事有多"令人惊讶"

```
I(x) = -log P(x)
```

概率越小，发生时携带的信息越多。`P=1` 时 `I=0`（确定的事没有信息量）；`P→0` 时 `I→∞`。

### 熵：平均惊讶程度 = 不确定性

```
H(X) = -Σ P(xᵢ) log P(xᵢ)
```

| 分布 | 熵 | 解释 |
|---|---|---|
| 确定（某类概率为 1） | 0 | 完全没有不确定性 |
| 均匀分布（k 个等概类别） | `log k` | **最大熵**，最不确定 |
| 二分类 p=0.5 | 1 bit | 二分类的最大熵 |
| 二分类 p=0.9 | 0.469 bit | 较确定 |

**在决策树中的用途**：节点的熵衡量该节点样本的"混乱程度"。分裂的目标是让子节点的加权熵尽可能低（见 KB-ALGO-006）。

### 交叉熵：用错误的分布去编码真实分布的代价

```
H(P, Q) = -Σ P(xᵢ) log Q(xᵢ)
```

`P` 是真实分布，`Q` 是模型预测分布。**这就是分类任务的标准损失函数**。

对于分类问题，真实分布 `P` 是 one-hot（正确类别概率为 1），因此：

```
L = -log Q(正确类别)
```

**惩罚特性**：
| 对正确类别的预测概率 | 损失 |
|---|---|
| 0.99 | 0.010 |
| 0.90 | 0.105 |
| 0.50 | 0.693 |
| 0.10 | 2.303 |
| 0.01 | 4.605 |

**越自信地犯错，惩罚越重**——这正是分类任务想要的行为。

### KL 散度：两个分布的差异

```
D_KL(P ‖ Q) = Σ P(xᵢ) log[ P(xᵢ) / Q(xᵢ) ] = H(P, Q) - H(P)
```

**关键关系**：

```
交叉熵 = 真实分布的熵 + KL散度
H(P,Q) =      H(P)     +  D_KL(P‖Q)
```

训练时 `P`（真实标签分布）固定，`H(P)` 是常数，因此**最小化交叉熵 ≡ 最小化 KL 散度**。这解释了为什么交叉熵是"让预测分布逼近真实分布"的合理目标。

**KL 散度的两个性质**：
- `D_KL ≥ 0`，当且仅当 `P = Q` 时为 0
- **非对称**：`D_KL(P‖Q) ≠ D_KL(Q‖P)`，因此它不是距离。需要对称度量时用 JS 散度。

### 互信息：两变量共享的信息量

```
I(X; Y) = H(X) - H(X|Y) = Σ P(x,y) log[ P(x,y) / (P(x)P(y)) ]
```

**含义**：知道 Y 后，X 的不确定性减少了多少。

| 性质 | 说明 |
|---|---|
| `I(X;Y) ≥ 0` | 非负 |
| `I(X;Y) = 0` ⟺ X ⊥ Y | 为 0 当且仅当独立 |
| 对称 | `I(X;Y) = I(Y;X)` |
| **能捕捉非线性关系** | 相对皮尔逊相关系数的核心优势 |

**在特征选择中的用途**：`sklearn.feature_selection.mutual_info_classif` 用互信息给特征打分。对于 `y = x²` 这类非线性关系，相关系数为 0 但互信息显著大于 0（见 KB-MATH-002）。

### 信息增益：决策树的分裂准则

```
IG(D, A) = H(D) - Σ (|Dᵥ|/|D|) H(Dᵥ)
```

即"分裂前的熵"减去"分裂后各子节点熵的加权平均"。选信息增益最大的特征分裂。

**信息增益的偏好问题**：它倾向于选择取值数目多的特征（极端情况：用户 ID 能把每个样本分到独立叶子，信息增益最大但毫无泛化能力）。C4.5 用**信息增益率**（除以特征自身的熵）修正这一偏好。

### 困惑度：语言模型的评估指标

```
PPL = exp( H ) = exp( -(1/N) Σ log P(wᵢ | w<ᵢ) )
```

直觉：模型在每个位置上平均"纠结于多少个候选词"。PPL=1 表示完全确定；PPL=10000 相当于在一万个词中随机猜（见 KB-NLP-003）。

## 数学表述

| 符号 | 含义 |
|---|---|
| `H(X)` | 随机变量 X 的熵 |
| `H(X\|Y)` | 条件熵 |
| `H(P,Q)` | P 与 Q 的交叉熵 |
| `D_KL(P‖Q)` | KL 散度 |
| `I(X;Y)` | 互信息 |
| `log` | 底为 2 时单位是 bit；底为 e 时单位是 nat（ML 中通常用 e） |

二分类交叉熵（对数损失）：

```
L = -(1/n) Σᵢ [ yᵢ log ŷᵢ + (1-yᵢ) log(1-ŷᵢ) ]
```

多分类交叉熵：

```
L = -(1/n) Σᵢ Σ_c y_{i,c} log ŷ_{i,c}
```

## 关键参数

| 参数 | 作用 | 推荐值 |
|---|---|---|
| 对数底 | 决定单位（bit / nat） | ML 中统一用自然对数 |
| 数值稳定项 ε | 防止 `log(0)` 产生 `-inf` | 1e-12 ~ 1e-8 |
| 决策树 `criterion` | `gini` 或 `entropy` | 默认 `gini`（更快，效果几乎相同） |
| 标签平滑系数 | 把硬标签软化，防过度自信 | 0.05 ~ 0.1 |

## 适用条件

- 解释为什么分类用交叉熵而非 MSE
- 理解决策树的分裂准则
- 做能捕捉非线性关系的特征筛选
- 评估语言模型（困惑度）
- 理解知识蒸馏、变分推断中的 KL 项

## 不适用条件

- **不需要严格的信息论课程**。编码定理、信道容量等内容与机器学习应用无关。
- **KL 散度不是距离**，不满足对称性和三角不等式，不能用于需要度量性质的场合（如聚类中的距离矩阵）。
- **互信息的估计在连续高维变量上不可靠**。样本量不足时估计方差很大，不宜作为唯一的特征筛选依据。
- **信息增益不宜直接用于高基数类别特征**，会严重偏向取值多的特征。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 交叉熵和 KL 散度是一回事 | 差一个常数项 `H(P)` | 训练时等价，概念上不同 |
| `D_KL(P‖Q) = D_KL(Q‖P)` | KL 散度非对称 | 需要对称性时用 JS 散度 |
| 分类任务用 MSE 也可以 | Sigmoid+MSE 非凸且梯度消失 | 分类用交叉熵（见 KB-CORE-003） |
| 熵越大越好 | 熵是不确定性度量，无好坏之分 | 看语境：决策树要降熵，最大熵模型要升熵 |
| 直接算 `log(p)` | p 可能为 0 导致 `-inf` 或 NaN | 加 ε：`log(p + 1e-12)`；或用框架内置的稳定实现 |
| 用信息增益选高基数特征 | 严重偏向取值多的特征 | 用信息增益率或基尼；或先对高基数特征做编码 |

## 最小代码模板

```python
import numpy as np

def entropy(p, eps=1e-12):
    """离散分布的熵（自然对数）。"""
    p = np.asarray(p, dtype=float)
    p = p / p.sum()
    return float(-np.sum(p * np.log(p + eps)))

def cross_entropy(p_true, q_pred, eps=1e-12):
    return float(-np.sum(np.asarray(p_true) * np.log(np.asarray(q_pred) + eps)))

def kl_divergence(p, q, eps=1e-12):
    p, q = np.asarray(p, float), np.asarray(q, float)
    return float(np.sum(p * np.log((p + eps) / (q + eps))))

# ── 熵：均匀分布最大 ──────────────────────
print(f"确定分布 [1,0,0]     熵 = {entropy([1,0,0]):.4f}")
print(f"均匀分布 [1/3]*3     熵 = {entropy([1/3]*3):.4f}  (= ln3 = {np.log(3):.4f})")
print(f"偏斜分布 [.8,.1,.1]  熵 = {entropy([.8,.1,.1]):.4f}")

# ── 交叉熵 = 熵 + KL 散度 ─────────────────
p = np.array([0.7, 0.2, 0.1])
q = np.array([0.5, 0.3, 0.2])
print(f"\nH(P)={entropy(p):.4f}  KL(P||Q)={kl_divergence(p,q):.4f}  "
      f"H(P,Q)={cross_entropy(p,q):.4f}")
print(f"验证 H(P)+KL = {entropy(p)+kl_divergence(p,q):.4f}")
print(f"非对称性: KL(Q||P)={kl_divergence(q,p):.4f} ≠ KL(P||Q)")

# ── 分类损失：越自信地错，罚得越重 ────────
print("\n真实类别为 0 时的损失:")
for conf in (0.99, 0.9, 0.5, 0.1, 0.01):
    print(f"  预测概率 {conf:.2f} → 损失 {-np.log(conf):.4f}")

# ── 信息增益：决策树分裂准则 ──────────────
def information_gain(y_parent, splits):
    """splits: list of 子节点标签数组"""
    def node_entropy(y):
        _, counts = np.unique(y, return_counts=True)
        return entropy(counts)
    n = len(y_parent)
    child = sum(len(s) / n * node_entropy(s) for s in splits if len(s) > 0)
    return node_entropy(y_parent) - child

y = np.array([0]*8 + [1]*8)
good = [y[:8], y[8:]]                        # 完美分裂
bad  = [y[:4].tolist()+y[8:12].tolist(), y[4:8].tolist()+y[12:].tolist()]
print(f"\n完美分裂 IG = {information_gain(y, [np.array(s) for s in good]):.4f}")
print(f"无效分裂 IG = {information_gain(y, [np.array(s) for s in bad]):.4f}")

# ── 互信息 vs 相关系数：捕捉非线性 ────────
from sklearn.feature_selection import mutual_info_regression
rng = np.random.default_rng(0)
x = rng.uniform(-3, 3, 3000)
for name, y_rel in [("线性 y=2x", 2*x), ("非线性 y=x²", x**2), ("无关 y=噪声", rng.normal(size=3000))]:
    corr = np.corrcoef(x, y_rel)[0, 1]
    mi = mutual_info_regression(x.reshape(-1, 1), y_rel, random_state=0)[0]
    print(f"{name:14s} 相关系数 {corr:+.3f} | 互信息 {mi:.3f}")
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-002 | 熵定义在概率分布之上 |
| 应用 | KB-CORE-003 | 交叉熵是分类任务的标准损失 |
| 应用 | KB-ALGO-006 | 信息增益是决策树的分裂准则之一 |
| 应用 | KB-CORE-007 | 互信息用于非线性特征筛选 |
| 应用 | KB-NLP-003 | 困惑度是熵的指数形式 |

## 检索关键词

信息论, information theory, 熵, entropy, 自信息, self-information, 交叉熵, cross entropy, 对数损失, log loss, KL散度, KL divergence, 相对熵, relative entropy, JS散度, JS divergence, 互信息, mutual information, 信息增益, information gain, 信息增益率, gain ratio, 条件熵, conditional entropy, 困惑度, perplexity, 基尼不纯度, gini impurity, 最大熵, maximum entropy
