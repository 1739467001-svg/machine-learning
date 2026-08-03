---
id: KB-ALGO-003
title: K 近邻 KNN
category: 经典算法
subcategory: 基于实例
tags: [监督学习, 分类, 回归, 基于实例, 懒惰学习, 维度灾难, 距离度量]
difficulty: 入门
prerequisites: [KB-MATH-001, KB-CORE-001]
related: [KB-ALGO-009, KB-ALGO-010, KB-CORE-007]
applicable_tasks: [二分类, 多分类, 回归, 异常检测]
data_types: [结构化表格]
api: sklearn.neighbors.KNeighborsClassifier
updated: 2026-08-02
---

# K 近邻 KNN

## 一句话定义

KNN 通过找出与待预测样本最相近的 K 个训练样本，用它们的标签投票（分类）或平均（回归）来做预测，训练阶段不学习任何参数。

## 核心原理

### 懒惰学习

| 阶段 | KNN 做什么 | 常规模型做什么 |
|---|---|---|
| 训练 | **只存储数据**，几乎零成本 | 学习参数，成本高 |
| 预测 | 计算与全部训练样本的距离，成本高 | 一次前向计算，成本低 |

这种"把计算推迟到预测时"的策略称为**懒惰学习（Lazy Learning）**，也叫基于实例的学习。

**工程后果**：KNN 不适合高并发在线服务——每次预测都要遍历全部训练数据。

### K 值的影响

| K | 决策边界 | 偏差 | 方差 | 风险 |
|---|---|---|---|---|
| 1 | 极不规则，完全跟随训练点 | 低 | **极高** | 严重过拟合，对噪声敏感 |
| 适中（5–20） | 平滑合理 | 中 | 中 | 理想 |
| N（全部样本） | 恒定 | **极高** | 0 | 永远预测多数类，严重欠拟合 |

**K 是 KNN 唯一重要的超参数**，通过交叉验证选择。经验起点：`K ≈ √n`，再在其附近搜索。分类任务 K 取奇数可避免平票。

### 距离度量

| 度量 | 公式 | 适用 |
|---|---|---|
| **欧氏距离** | `√Σ(xᵢ-yᵢ)²` | 默认；连续特征 |
| 曼哈顿距离 | `Σ\|xᵢ-yᵢ\|` | 高维时有时更稳健 |
| 闵可夫斯基 | `(Σ\|xᵢ-yᵢ\|^p)^(1/p)` | p=1 曼哈顿，p=2 欧氏 |
| **余弦距离** | `1 - cos(x,y)` | 文本、只关心方向不关心长度 |
| 汉明距离 | 不同位的个数 | 类别/二值特征 |

### 维度灾难：KNN 的致命弱点

高维空间中，所有点对之间的距离趋于相等，"最近邻"失去意义。

```
维度 d 增加时：
  最远距离 - 最近距离
  ───────────────────  →  0
      最近距离
```

**经验阈值**：特征数超过约 20 时 KNN 效果开始明显下降；超过 50 基本不可用。

**缓解手段**：先用 PCA 降维（见 KB-ALGO-010）、特征选择、或改用树模型。

### 必须标准化

KNN 完全基于距离。若特征 A 范围 `[0,1]`、特征 B 范围 `[0,100000]`，距离几乎完全由 B 决定，A 的信息被淹没。

**这是 KNN 最常见的使用错误**，且后果严重（准确率可能下降 20+ 个百分点）。

### 加权投票

| `weights` | 机制 | 适用 |
|---|---|---|
| `uniform` | K 个邻居等权投票 | 默认 |
| `distance` | 按距离倒数加权，近的邻居影响更大 | K 较大时效果更好 |

## 数学表述

| 符号 | 含义 |
|---|---|
| `N_k(x)` | x 的 K 个最近邻集合 |
| `d(·,·)` | 距离函数 |

**分类**（多数投票）：

```
ŷ = argmax_c  Σ_{xᵢ ∈ N_k(x)}  I(yᵢ = c) · wᵢ
```

**回归**（加权平均）：

```
ŷ = Σ_{xᵢ ∈ N_k(x)} wᵢ yᵢ / Σ wᵢ
```

距离加权时 `wᵢ = 1 / (d(x, xᵢ) + ε)`。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `n_neighbors` (K) | 参与投票的邻居数 | 更平滑，偏差↑方差↓ | 更复杂，易过拟合 | 交叉验证选；起点 √n，分类取奇数 |
| `weights` | 投票权重 | — | — | `uniform` 或 `distance` |
| `metric` | 距离度量 | — | — | `minkowski` (p=2)；文本用 `cosine` |
| `p` | 闵可夫斯基阶数 | — | — | 2（欧氏）；高维可试 1 |
| `algorithm` | 近邻搜索算法 | — | — | `auto`；`kd_tree` 低维快，`brute` 高维/稀疏 |
| `n_jobs` | 并行度 | — | — | -1 |

## 适用条件

- 特征数少（< 20）且样本量适中（< 10 万）
- 决策边界高度不规则、局部结构复杂
- 需要一个无需训练的快速基线
- 推荐系统的协同过滤（基于用户/物品相似度）
- 异常检测（到 K 近邻的平均距离异常大者为离群点）

## 不适用条件

- **高维数据**（> 20–50 维）→ 维度灾难
- **大规模训练集**（> 10 万）→ 预测太慢
- **需要低延迟在线推理** → 每次预测都要全量扫描
- **特征未标准化** → 结果无意义
- **存在大量无关特征** → 距离被噪声主导，KNN 无法自动忽略无关特征（树模型可以）
- **需要模型可解释性** → 只能说"因为邻居是这样"，无法给出特征级解释

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 不标准化就用 | 大量纲特征主导距离 | **必须 StandardScaler** |
| 在交叉验证外做标准化 | 数据泄漏 | 用 Pipeline |
| K 取偶数做二分类 | 可能平票 | 取奇数 |
| 高维数据用 KNN | 维度灾难 | 先降维或换模型 |
| 认为 KNN"不需要训练所以很快" | 训练快但**预测极慢** | 评估总成本时看预测阶段 |
| 类别不平衡时直接用 | 多数类邻居天然更多 | 用 `weights="distance"` + 调整阈值，或重采样 |
| 认为 KNN 能自动忽略无关特征 | 无关特征同样计入距离 | 先做特征选择 |

## 最小代码模板

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import cross_val_score, GridSearchCV

# ══ 标准用法：必须 Pipeline + 标准化 ═══════
def build_knn(k=5, weights="uniform", metric="minkowski"):
    return Pipeline([
        ("scaler", StandardScaler()),                       # ★ 必须
        ("knn", KNeighborsClassifier(n_neighbors=k, weights=weights,
                                     metric=metric, n_jobs=-1)),
    ])

# ══ 标准化的影响：量化验证 ═════════════════
knn_raw = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
s_raw = cross_val_score(knn_raw, X, y, cv=5, scoring="accuracy").mean()
s_std = cross_val_score(build_knn(5), X, y, cv=5, scoring="accuracy").mean()
print(f"未标准化 {s_raw:.4f} → 标准化 {s_std:.4f} （提升 {s_std-s_raw:+.4f}）")

# ══ 选 K：交叉验证曲线 ═════════════════════
def tune_k(X, y, k_range=range(1, 31, 2), cv=5, scoring="accuracy"):
    scores = [cross_val_score(build_knn(k), X, y, cv=cv,
                              scoring=scoring, n_jobs=-1).mean() for k in k_range]
    best_k = list(k_range)[int(np.argmax(scores))]
    plt.figure(figsize=(8, 4))
    plt.plot(list(k_range), scores, "o-")
    plt.axvline(best_k, color="r", ls="--", label=f"最优 K={best_k}")
    plt.xlabel("K"); plt.ylabel(scoring); plt.legend(); plt.grid(alpha=.3)
    print(f"最优 K = {best_k}，{scoring} = {max(scores):.4f}")
    print(f"参考起点 √n = {int(np.sqrt(len(y)))}")
    return best_k

# ══ 维度灾难：量化演示 ═════════════════════
def demo_curse_of_dimensionality(n=1000, dims=(2, 5, 10, 20, 50, 100, 200)):
    rng = np.random.default_rng(0)
    print("\n维度  最近/最远距离比  （越接近 1 说明距离越无区分度）")
    for d in dims:
        pts = rng.standard_normal((n, d))
        q = rng.standard_normal(d)
        dist = np.linalg.norm(pts - q, axis=1)
        print(f"{d:4d}   {dist.min()/dist.max():.4f}")

demo_curse_of_dimensionality()
# 维度越高比值越接近 1 → "最近邻"不再有意义

# ══ 高维缓解：先 PCA 再 KNN ════════════════
knn_pca = Pipeline([
    ("scaler", StandardScaler()),
    ("pca", PCA(n_components=0.95)),        # 保留 95% 方差
    ("knn", KNeighborsClassifier(n_neighbors=5, n_jobs=-1)),
])

# ══ 完整调参 ═══════════════════════════════
grid = GridSearchCV(
    build_knn(),
    {"knn__n_neighbors": range(1, 31, 2),
     "knn__weights": ["uniform", "distance"],
     "knn__p": [1, 2]},
    cv=5, scoring="f1_macro", n_jobs=-1)
# grid.fit(X, y); print(grid.best_params_, grid.best_score_)

# ══ KNN 做异常检测 ═════════════════════════
def knn_outlier_score(X, k=10):
    """到 K 近邻的平均距离，越大越异常。"""
    from sklearn.neighbors import NearestNeighbors
    Xs = StandardScaler().fit_transform(X)
    nn = NearestNeighbors(n_neighbors=k + 1).fit(Xs)   # +1 因为包含自己
    dist, _ = nn.kneighbors(Xs)
    return dist[:, 1:].mean(axis=1)                     # 去掉自己那一列

scores = knn_outlier_score(X, k=10)
threshold = np.percentile(scores, 99)
print(f"\n异常样本数（Top 1%）: {(scores > threshold).sum()}")
```

## 复杂度

| 操作 | 时间 | 空间 |
|---|---|---|
| 训练 | O(1)（仅存储） | **O(nd)（存全部数据）** |
| 预测（暴力） | O(nd) 每个样本 | O(1) |
| 预测（KD-Tree，低维） | O(d log n) | O(nd) |

**KD-Tree 在 d > 20 时退化为暴力搜索**，这也是维度灾难的一种体现。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-001 | 距离度量基于向量运算 |
| 对比 | KB-ALGO-009 | K-Means 是无监督聚类，KNN 是有监督分类 |
| 缓解 | KB-ALGO-010 | PCA 降维缓解维度灾难 |
| 相关 | KB-CORE-007 | 必须标准化 |

## 检索关键词

K近邻, KNN, K-Nearest Neighbors, 懒惰学习, lazy learning, 基于实例, instance-based, 欧氏距离, euclidean, 曼哈顿距离, manhattan, 闵可夫斯基, minkowski, 余弦距离, cosine, 维度灾难, curse of dimensionality, KD树, kd-tree, 球树, ball tree, K值选择, 距离加权, distance weighting, 标准化, 异常检测
