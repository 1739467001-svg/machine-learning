---
id: KB-ALGO-010
title: 降维与 PCA
category: 经典算法
subcategory: 降维
tags: [无监督学习, 降维, PCA, SVD, t-SNE, UMAP, 可视化, 维度灾难]
difficulty: 中级
prerequisites: [KB-MATH-001]
related: [KB-ALGO-003, KB-ALGO-009, KB-CORE-007]
applicable_tasks: [降维, 数据预处理]
data_types: [结构化表格, 图像]
api: sklearn.decomposition.PCA
updated: 2026-08-02
---

# 降维与 PCA

## 一句话定义

降维把高维数据投影到低维空间，PCA 通过保留方差最大的正交方向来实现，主要用于可视化、去噪、加速训练与缓解维度灾难。

## 核心原理

### PCA 的思想

**找到数据中方差最大的方向，把数据投影上去。**

```
原始二维数据（相关性强）：      投影到第一主成分：
     ╱ ●                       所有点压到这条线上
   ● ╱ ●   ●                   保留了大部分变异信息
  ● ╱  ●                       ●─●─●●─●─●●─●
 ● ╱ ●
```

**为什么保留方差最大的方向**：方差大 = 样本在该方向上差异大 = 该方向携带更多区分信息。方差接近 0 的方向上所有样本几乎相同，删掉损失很小。

### 计算步骤

```
① 标准化数据（★ 必须，否则量纲大的特征主导主成分）
② 计算协方差矩阵 C = XᵀX / (n-1)
③ 对 C 做特征分解，得到特征值 λ 与特征向量 v
④ 按特征值降序排列，前 k 个特征向量即前 k 个主成分
⑤ 投影：X_new = X · V_k
```

实际实现用 **SVD** 而非显式计算协方差矩阵——数值更稳定且更快。

### 主成分的性质

| 性质 | 说明 |
|---|---|
| 正交 | 主成分之间互不相关 |
| 有序 | 第 1 主成分方差最大，依次递减 |
| 线性组合 | 每个主成分是原特征的加权和 |
| **不可解释** | "主成分1"没有业务含义（这是最大代价） |

### 选择保留多少主成分

| 方法 | 做法 |
|---|---|
| **累计解释方差** | 保留到累计 ≥ 90%/95%（**最常用**） |
| 碎石图 | 画特征值曲线，找拐点 |
| Kaiser 准则 | 保留特征值 > 1 的成分（标准化后） |
| 下游任务表现 | 用交叉验证直接选使模型效果最好的维数 |

sklearn 支持 `n_components=0.95` 直接指定方差比例。

### 降维方法对比

| 方法 | 线性 | 保持结构 | 可 transform 新数据 | 主要用途 |
|---|---|---|---|---|
| **PCA** | 是 | 全局方差 | ✅ | 通用降维、去噪、加速 |
| Kernel PCA | 否 | 非线性全局 | ✅ | 非线性结构 |
| **t-SNE** | 否 | **局部邻域** | ❌ | **仅可视化** |
| **UMAP** | 否 | 局部+部分全局 | ✅ | 可视化 + 降维 |
| LDA | 是 | **类别可分性** | ✅ | **有监督**降维 |
| 自编码器 | 否 | 可学习 | ✅ | 深度学习场景 |
| NMF | 是 | 非负部分 | ✅ | 主题建模、非负数据 |
| TruncatedSVD | 是 | 全局方差 | ✅ | **稀疏矩阵**（文本 TF-IDF） |

### t-SNE 的重要限制

t-SNE 是可视化利器，但有三个必须知道的限制：

1. **只能用于可视化，不能作为特征输入下游模型**——它没有 `transform` 方法，无法处理新数据
2. **簇之间的距离没有意义**——只保持局部邻域关系，图上两个簇离得远不代表实际差异大
3. **簇的大小没有意义**——t-SNE 会把密集区域展开、稀疏区域压缩

**`perplexity` 参数**（约等于"每个点考虑多少个邻居"）显著影响结果，建议尝试 5/30/50 三个值对比。

**UMAP 通常优于 t-SNE**：更快、更好地保持全局结构、且支持 `transform` 新数据。

### LDA：有监督降维

PCA 找方差最大方向（不看标签），LDA 找**类别可分性最好**的方向。

```
PCA 的方向：数据整体方差最大        LDA 的方向：类间距离/类内距离 最大
   ●●●○○○  ← 投影后混在一起          ●●● | ○○○  ← 投影后分得开
```

**限制**：LDA 最多降到 `n_classes - 1` 维。二分类任务只能降到 1 维。

## 数学表述

| 符号 | 含义 |
|---|---|
| `C` | 协方差矩阵 |
| `λᵢ` | 第 i 个特征值 |
| `vᵢ` | 第 i 个特征向量（主成分方向） |
| `V_k` | 前 k 个主成分构成的矩阵 |

**协方差矩阵与特征分解**：

```
C = XᵀX / (n-1)          （X 已中心化）
C vᵢ = λᵢ vᵢ
```

**解释方差比**：

```
explained_variance_ratio_i = λᵢ / Σⱼ λⱼ
```

**投影与重构**：

```
降维：  Z = X V_k                （n×d → n×k）
重构：  X̂ = Z V_kᵀ               （有损）
重构误差 = Σ_{j>k} λⱼ
```

**SVD 关系**：`X = UΣVᵀ`，则 `V` 的列就是主成分，`λᵢ = σᵢ²/(n-1)`。

## 关键参数

| 参数 | 算法 | 作用 | 推荐值 |
|---|---|---|---|
| `n_components` | PCA | 保留维数或方差比例 | `0.95`（方差比）或用碎石图定 |
| `svd_solver` | PCA | 求解器 | `auto`；大数据用 `randomized` |
| `whiten` | PCA | 是否白化（各成分方差归一） | False；下游用距离类算法时可 True |
| `perplexity` | t-SNE | 邻居数量尺度 | 5–50，默认 30；样本少时调小 |
| `n_iter` | t-SNE | 迭代次数 | ≥ 1000 |
| `n_neighbors` | UMAP | 局部邻域大小 | 15；调大保留更多全局结构 |
| `min_dist` | UMAP | 低维空间最小间距 | 0.1；调小则簇更紧凑 |
| `kernel` | KernelPCA | 核函数 | `rbf` |
| `random_state` | 全部 | 种子 | **必须固定** |

## 适用条件

- **高维数据可视化**（降到 2D/3D）——最常用场景
- 缓解维度灾难（KNN、K-Means 前的预处理）
- 加速训练（特征从上千降到几十）
- 去噪（丢弃方差极小的方向）
- 处理多重共线性（主成分互不相关）
- 压缩存储

## 不适用条件

- **需要保留特征可解释性** → 主成分是原特征的线性组合，无业务含义
- **数据结构本质非线性** → PCA 只捕捉线性结构；用 Kernel PCA、UMAP 或自编码器
- **树模型的预处理** → 树模型不受维度灾难困扰，且 PCA 会破坏其轴平行切分的效率，通常**降低**效果
- **特征本身已经很少**（< 10）→ 收益有限
- **方差小的方向恰好是关键信号** → PCA 假设"方差大=信息多"，这不总成立（如某个取值罕见但极重要的特征）
- **t-SNE 结果作为下游特征** → 无 transform，且距离无意义

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| PCA 前不标准化 | 量纲大的特征主导主成分 | **必须 StandardScaler** |
| 在全部数据上 fit PCA | 测试集信息泄漏 | 训练集 `fit_transform`，其他 `transform`；用 Pipeline |
| 对树模型做 PCA | 通常降低效果 | 树模型直接用原特征 |
| 认为 PCA 一定提升效果 | 会丢失信息 | 用交叉验证对比有无 PCA |
| 用 t-SNE 结果作为模型输入 | 无 transform；距离无意义 | 用 PCA 或 UMAP |
| 解读 t-SNE 图上簇间距离 | 只保持局部邻域 | 只看"哪些点聚在一起"，不看距离远近 |
| 认为 PCA 能做特征选择 | PCA 是特征**变换**不是**选择** | 需要选择原特征用 L1 或树重要性 |
| 对稀疏矩阵用 PCA | 中心化会破坏稀疏性、内存爆炸 | 用 `TruncatedSVD` |
| 用 PCA 处理类别不平衡 | 无关 | 用重采样或类别权重 |

## 最小代码模板

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA, TruncatedSVD, KernelPCA
from sklearn.manifold import TSNE
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis as LDA
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score

# ══ 选择保留多少主成分 ═════════════════════
def analyze_pca(X, variance_targets=(0.8, 0.9, 0.95, 0.99)):
    Xs = StandardScaler().fit_transform(X)          # ★ 必须标准化
    pca = PCA().fit(Xs)
    cum = np.cumsum(pca.explained_variance_ratio_)

    print(f"原始维度: {X.shape[1]}")
    for t in variance_targets:
        n = int(np.argmax(cum >= t) + 1)
        print(f"  保留 {t:.0%} 方差 → {n} 维（压缩 {1 - n/X.shape[1]:.1%}）")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(range(1, len(cum) + 1), cum, "o-")
    ax[0].axhline(0.95, color="r", ls="--", label="95% 方差")
    ax[0].set_xlabel("主成分数"); ax[0].set_ylabel("累计解释方差"); ax[0].legend()
    ax[1].plot(range(1, min(31, len(pca.explained_variance_) + 1)),
               pca.explained_variance_[:30], "s-")
    ax[1].set_title("碎石图（找拐点）"); ax[1].set_xlabel("主成分序号")
    for a in ax: a.grid(alpha=.3)
    plt.tight_layout()
    return pca, cum

# ══ 正确用法：放进 Pipeline 防泄漏 ═════════
def build_pca_pipeline(model, n_components=0.95):
    return make_pipeline(
        StandardScaler(),               # ★ 必须在 PCA 之前
        PCA(n_components=n_components, random_state=42),
        model,
    )

# ══ 验证 PCA 是否真的有帮助 ════════════════
def should_use_pca(X, y, model, cv=5, scoring="accuracy"):
    """不要假设 PCA 一定提升效果，用实验验证。"""
    base = make_pipeline(StandardScaler(), model)
    s_base = cross_val_score(base, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"不用 PCA: {s_base.mean():.4f} ± {s_base.std():.4f}")

    for var in (0.8, 0.9, 0.95, 0.99):
        pipe = build_pca_pipeline(model, var)
        s = cross_val_score(pipe, X, y, cv=cv, scoring=scoring, n_jobs=-1)
        n_comp = PCA(var).fit(StandardScaler().fit_transform(X)).n_components_
        delta = s.mean() - s_base.mean()
        print(f"PCA {var:.0%} ({n_comp:3d}维): {s.mean():.4f} ± {s.std():.4f} "
              f"({delta:+.4f})")

# ══ 主成分的构成：部分挽回可解释性 ═════════
def interpret_components(X_df, n_components=3, top_k=5):
    Xs = StandardScaler().fit_transform(X_df)
    pca = PCA(n_components=n_components).fit(Xs)
    for i, comp in enumerate(pca.components_):
        s = pd.Series(comp, index=X_df.columns)
        top = s.abs().nlargest(top_k).index
        parts = [f"{s[f]:+.2f}·{f}" for f in top]
        print(f"PC{i+1} (解释方差 {pca.explained_variance_ratio_[i]:.1%}): "
              + " ".join(parts))
    # 若 PC1 的载荷集中在少数几个语义相关的特征上，可赋予它一个业务名称

# ══ 可视化：PCA vs t-SNE vs UMAP ═══════════
def compare_visualizations(X, y, sample_size=3000, random_state=42):
    rng = np.random.default_rng(random_state)
    idx = rng.choice(len(X), min(sample_size, len(X)), replace=False)
    Xs = StandardScaler().fit_transform(X)[idx]
    ys = np.asarray(y)[idx]

    embeddings = {"PCA": PCA(2, random_state=random_state).fit_transform(Xs)}
    # t-SNE 前先用 PCA 降到 50 维是标准做法（提速且降噪）
    X_pre = PCA(min(50, Xs.shape[1]), random_state=random_state).fit_transform(Xs)
    embeddings["t-SNE"] = TSNE(2, perplexity=30, init="pca",
                               random_state=random_state).fit_transform(X_pre)
    try:
        import umap
        embeddings["UMAP"] = umap.UMAP(n_neighbors=15, min_dist=0.1,
                                       random_state=random_state).fit_transform(X_pre)
    except ImportError:
        pass

    fig, axes = plt.subplots(1, len(embeddings), figsize=(6 * len(embeddings), 5))
    for ax, (name, emb) in zip(np.atleast_1d(axes), embeddings.items()):
        ax.scatter(emb[:, 0], emb[:, 1], c=ys, cmap="tab10", s=8, alpha=.6)
        ax.set_title(name)
    plt.tight_layout()
    print("提示：t-SNE 图上簇间距离与簇大小均无意义，只看哪些点聚在一起")
    return embeddings

# ══ 稀疏矩阵（文本）用 TruncatedSVD ═════════
# from sklearn.feature_extraction.text import TfidfVectorizer
# lsa = make_pipeline(TfidfVectorizer(), TruncatedSVD(n_components=100, random_state=42))
# ★ 不要对稀疏矩阵用 PCA：中心化会破坏稀疏性导致内存爆炸

# ══ LDA：有监督降维 ════════════════════════
# lda = LDA(n_components=min(n_classes - 1, X.shape[1]))
# X_lda = lda.fit_transform(Xs, y)     # ★ 最多降到 n_classes-1 维
```

## 复杂度

| 方法 | 时间 |
|---|---|
| PCA（完整 SVD） | O(min(n²d, nd²)) |
| PCA（randomized） | O(n·d·k) |
| t-SNE | O(n²)（Barnes-Hut 优化到 O(n log n)） |
| UMAP | ≈ O(n^1.14) |

**t-SNE 在样本超过约 1 万时很慢**，标准做法是先用 PCA 降到 50 维再跑 t-SNE。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-001 | PCA 的核心是协方差矩阵的特征分解 |
| 应用 | KB-ALGO-003 | 降维缓解 KNN 的维度灾难 |
| 应用 | KB-ALGO-009 | 高维数据应先降维再聚类 |
| 相关 | KB-CORE-007 | PCA 属于特征变换而非特征选择 |

## 检索关键词

降维, dimensionality reduction, PCA, 主成分分析, principal component analysis, 主成分, principal component, 解释方差, explained variance, 碎石图, scree plot, 协方差矩阵, covariance matrix, 特征值, eigenvalue, SVD, 奇异值分解, TruncatedSVD, LSA, 潜在语义分析, Kernel PCA, t-SNE, perplexity, UMAP, LDA, 线性判别分析, NMF, 自编码器, autoencoder, 白化, whitening, 维度灾难, 可视化
