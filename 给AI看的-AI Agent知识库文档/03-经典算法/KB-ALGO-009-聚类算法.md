---
id: KB-ALGO-009
title: 聚类算法
category: 经典算法
subcategory: 聚类
tags: [无监督学习, 聚类, K-Means, DBSCAN, 层次聚类, 轮廓系数, 肘部法则]
difficulty: 中级
prerequisites: [KB-MATH-001, KB-CORE-001]
related: [KB-ALGO-003, KB-ALGO-010, KB-CORE-007]
applicable_tasks: [聚类, 异常检测]
data_types: [结构化表格]
api: sklearn.cluster.KMeans
updated: 2026-08-02
---

# 聚类算法

## 一句话定义

聚类在没有标签的情况下把相似样本自动分组，其结果没有客观正确答案——好坏最终由业务可解释性判定，而非仅由数值指标。

## 核心原理

### K-Means

四步迭代（Lloyd 算法）：

```
① 随机选 K 个点作为初始中心
② 把每个样本分配给最近的中心
③ 重新计算每组的中心（取均值）
④ 重复 ②③ 直到中心不再变化
```

**目标**：最小化簇内平方和（Inertia / WCSS）。

**三个前提假设**（不满足时效果差）：

| 假设 | 违反时的表现 | 替代方案 |
|---|---|---|
| 簇是**球形**的 | 长条形/环形簇被切碎 | DBSCAN、谱聚类 |
| 簇大小**相近** | 大簇被拆分，小簇被吞并 | GMM、DBSCAN |
| 簇密度相近 | 稀疏簇被合并 | DBSCAN |

**其他重要特性**：
- 必须**事先指定 K**
- 对**初始中心敏感** → 用 `n_init=10` 多次初始化取最优（sklearn 的 `k-means++` 已大幅缓解）
- 对**异常值敏感**（中心是均值）→ 可用 K-Medoids
- **必须标准化**（基于欧氏距离）

### 选择 K 的方法

| 方法 | 原理 | 局限 |
|---|---|---|
| **肘部法则** | Inertia 随 K 下降，找"拐点" | 拐点常常不明显，主观性强 |
| **轮廓系数** | 衡量簇内紧密度与簇间分离度，`[-1,1]` 越大越好 | 偏好球形簇 |
| Calinski-Harabasz | 簇间/簇内方差比，越大越好 | 偏好球形簇 |
| Davies-Bouldin | 簇间相似度，越小越好 | — |
| Gap Statistic | 与随机数据基准对比 | 计算成本高 |
| **业务可解释性** | 每个簇能否被赋予业务含义 | **最终判据** |

**实践建议**：同时看轮廓系数与肘部图，取交集中的候选 K，再逐一检查每个簇的业务画像。**能讲清楚每个簇是什么人/什么东西，才是有效的聚类。**

### DBSCAN：基于密度

用两个参数定义"密集区域"：

| 参数 | 含义 |
|---|---|
| `eps` | 邻域半径 |
| `min_samples` | 成为核心点所需的邻域内最小样本数 |

样本被分为三类：核心点、边界点、**噪声点**（不属于任何簇）。

| 优点 | 缺点 |
|---|---|
| **不需要指定簇数** | 参数 `eps` 敏感且难选 |
| **能发现任意形状的簇** | 密度差异大的数据表现差 |
| **自动识别噪声/异常点** | 高维下密度概念失效 |
| 对异常值稳健 | 复杂度较高 |

**`eps` 的选择方法**：画 k-距离图（每个点到第 k 近邻的距离，排序后作图），取"拐点"处的距离作为 `eps`。

### 层次聚类

自底向上逐步合并最近的簇，产生一棵树状图（Dendrogram）。

| 连接方式 `linkage` | 特点 |
|---|---|
| `ward` | 最小化簇内方差；**默认推荐**，倾向等大球形簇 |
| `complete` | 最远点距离；紧凑簇 |
| `average` | 平均距离；折中 |
| `single` | 最近点距离；能发现链状结构，但易"链式效应" |

**优点**：不需要预先指定簇数（可从树状图选择切分高度）；结果确定性（无随机性）。
**缺点**：O(n²)~O(n³) 复杂度，样本量超过约 1 万就很慢。

### 高斯混合模型 GMM

假设数据由若干高斯分布混合生成，用 EM 算法估计参数。

| | K-Means | GMM |
|---|---|---|
| 归属 | 硬分配（属于或不属于） | **软分配**（属于每个簇的概率） |
| 簇形状 | 球形 | **椭圆**（可有不同协方差） |
| 输出 | 标签 | 标签 + 概率 |
| 速度 | 快 | 较慢 |

GMM 可视为 K-Means 的概率推广，能处理椭圆形和大小不等的簇。

### 算法选择速查

| 数据特点 | 推荐算法 |
|---|---|
| 球形簇、大小相近、知道 K | **K-Means** |
| 任意形状、有噪声、不知道 K | **DBSCAN** |
| 密度差异大、任意形状 | HDBSCAN / OPTICS |
| 椭圆簇、需要概率归属 | **GMM** |
| 需要层次结构、样本量小 | **层次聚类** |
| 样本量极大（百万级） | MiniBatchKMeans |

## 数学表述

| 符号 | 含义 |
|---|---|
| `Cₖ` | 第 k 个簇 |
| `μₖ` | 第 k 个簇的中心 |
| `a(i)` | 样本 i 到同簇其他点的平均距离 |
| `b(i)` | 样本 i 到最近异簇的平均距离 |

**K-Means 目标（Inertia）**：

```
J = Σₖ Σ_{xᵢ ∈ Cₖ} ‖xᵢ - μₖ‖²
```

**轮廓系数**：

```
s(i) = ( b(i) - a(i) ) / max( a(i), b(i) )
```

| s(i) | 含义 |
|---|---|
| ≈ 1 | 分配得很好 |
| ≈ 0 | 在两个簇的边界上 |
| < 0 | **可能分错簇** |

整体轮廓系数取所有样本的平均。**经验参考**：> 0.5 结构清晰；0.25–0.5 结构一般；< 0.25 结构薄弱。

## 关键参数

| 参数 | 算法 | 作用 | 推荐值 |
|---|---|---|---|
| `n_clusters` (K) | K-Means/层次/GMM | 簇数 | 肘部 + 轮廓 + 业务判断 |
| `n_init` | K-Means | 随机初始化次数 | 10（或 `"auto"`） |
| `init` | K-Means | 初始化方式 | `k-means++` |
| `max_iter` | K-Means | 最大迭代 | 300 |
| `eps` | DBSCAN | 邻域半径 | 用 k-距离图拐点确定 |
| `min_samples` | DBSCAN | 核心点最小邻居数 | `2 × 维度` 起步 |
| `linkage` | 层次聚类 | 连接方式 | `ward` |
| `covariance_type` | GMM | 协方差形式 | `full`（灵活）/ `diag`（快） |
| `random_state` | 全部 | 种子 | **必须固定** |

## 适用条件

- 用户/客户分群，形成可执行的运营策略
- 数据探索：发现数据中的自然分组
- 图像颜色量化、向量量化
- 异常检测（DBSCAN 的噪声点、离中心过远的点）
- 作为降维/可视化的辅助（先聚类再着色）
- 半监督学习中生成伪标签

## 不适用条件

- **有标签时不要用聚类做分类** → 监督学习效果远好于聚类
- **高维数据直接聚类** → 距离失去意义，先降维（PCA/UMAP）
- **未标准化的数据** → 大量纲特征主导距离
- **期望得到"客观正确"的分组** → 聚类结果依赖算法、参数、距离度量的选择
- **数据本身没有簇结构** → 任何算法都会强行分出簇，需先用轮廓系数或可视化确认结构存在
- **类别特征为主的数据** → 欧氏距离不适用；用 K-Modes 或 Gower 距离

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 不标准化就聚类 | 大量纲特征主导 | **必须 StandardScaler** |
| 只看轮廓系数选 K | 它偏好球形簇，且不反映业务价值 | 结合肘部法则 + 业务画像 |
| 认为聚类结果是"客观的" | 换算法/参数结果就变 | 明确说明方法与参数；做稳定性检验 |
| 对非球形数据用 K-Means | 假设不满足 | 用 DBSCAN 或谱聚类 |
| 高维数据直接聚类 | 维度灾难 | 先 PCA/UMAP 降维 |
| 不固定 `random_state` | 结果不可复现 | 固定种子；且用 `n_init≥10` |
| DBSCAN 的 `eps` 靠猜 | 结果对它极敏感 | 用 k-距离图确定 |
| 忽略 DBSCAN 的噪声点 | 噪声点可能是有价值的异常 | 单独分析标签为 -1 的样本 |
| 不检查簇的业务含义 | 得到无法落地的分组 | 输出每个簇的特征画像 |

## 最小代码模板

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering, MiniBatchKMeans
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score, calinski_harabasz_score, davies_bouldin_score
from sklearn.neighbors import NearestNeighbors

# ══ 必须标准化 ═════════════════════════════
Xs = StandardScaler().fit_transform(X)

# ══ 选 K：肘部 + 三种指标同时看 ════════════
def choose_k(Xs, k_range=range(2, 12)):
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=42).fit(Xs)
        rows.append({
            "K": k,
            "Inertia": km.inertia_,
            "轮廓系数": silhouette_score(Xs, km.labels_),
            "CH指数": calinski_harabasz_score(Xs, km.labels_),
            "DB指数": davies_bouldin_score(Xs, km.labels_),   # 越小越好
        })
    df = pd.DataFrame(rows)
    print(df.round(4).to_string(index=False))

    best_sil = int(df.loc[df["轮廓系数"].idxmax(), "K"])
    print(f"\n轮廓系数最优 K = {best_sil}（{df['轮廓系数'].max():.4f}）")
    if df["轮廓系数"].max() < 0.25:
        print("⚠ 最高轮廓系数 < 0.25：数据可能本就没有明显簇结构")

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    ax[0].plot(df["K"], df["Inertia"], "o-"); ax[0].set_title("肘部法则（找拐点）")
    ax[1].plot(df["K"], df["轮廓系数"], "s-", color="darkorange")
    ax[1].set_title("轮廓系数（越高越好）")
    for a in ax: a.set_xlabel("K"); a.grid(alpha=.3)
    plt.tight_layout()
    return df

# ══ 簇画像：判断聚类是否有业务价值 ═════════
def profile_clusters(X_df, labels):
    """输出每个簇在各特征上的均值，与全局均值对比。"""
    prof = X_df.copy()
    prof["cluster"] = labels
    summary = prof.groupby("cluster").mean()
    overall = X_df.mean()
    # 相对全局均值的偏离（标准化后更易读）
    relative = (summary - overall) / X_df.std()
    print("各簇特征偏离度（单位：标准差；|值|>0.5 为显著特征）:")
    print(relative.round(2).to_string())
    print(f"\n各簇规模: {pd.Series(labels).value_counts().sort_index().to_dict()}")
    for c in sorted(set(labels)):
        if c == -1:
            print(f"簇 {c}（噪声点）: {(labels == -1).sum()} 个，建议单独分析")
            continue
        top = relative.loc[c].abs().nlargest(3).index.tolist()
        desc = ", ".join(f"{f}{'高' if relative.loc[c, f] > 0 else '低'}" for f in top)
        print(f"簇 {c}: 主要特征 → {desc}")
    return relative

# ══ DBSCAN：用 k-距离图确定 eps ════════════
def find_eps(Xs, min_samples=5):
    nn = NearestNeighbors(n_neighbors=min_samples).fit(Xs)
    dist, _ = nn.kneighbors(Xs)
    kdist = np.sort(dist[:, -1])
    plt.figure(figsize=(8, 4))
    plt.plot(kdist)
    plt.xlabel("样本（按距离排序）"); plt.ylabel(f"到第 {min_samples} 近邻的距离")
    plt.title("k-距离图：取拐点处的距离作为 eps"); plt.grid(alpha=.3)
    # 用最大曲率点粗略估计拐点
    knee_idx = int(np.argmax(np.gradient(np.gradient(kdist))))
    print(f"建议 eps ≈ {kdist[knee_idx]:.3f}")
    return kdist[knee_idx]

def run_dbscan(Xs, eps, min_samples=5):
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(Xs)
    labels = db.labels_
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise = int((labels == -1).sum())
    print(f"簇数 {n_clusters} | 噪声点 {n_noise} ({n_noise/len(labels):.1%})")
    if n_noise / len(labels) > 0.4:
        print("⚠ 噪声占比过高：eps 可能太小")
    if n_clusters <= 1:
        print("⚠ 只找到 ≤1 个簇：eps 可能太大")
    if n_clusters > 1:
        mask = labels != -1
        print(f"轮廓系数（排除噪声）= {silhouette_score(Xs[mask], labels[mask]):.4f}")
    return labels

# ══ 稳定性检验：结果是否可靠 ═══════════════
def cluster_stability(Xs, k, n_trials=10, sample_frac=0.8):
    """对数据子采样多次聚类，看结果一致性（调整兰德指数）。"""
    from sklearn.metrics import adjusted_rand_score
    rng = np.random.default_rng(0)
    base = KMeans(k, n_init=10, random_state=42).fit_predict(Xs)
    scores = []
    for _ in range(n_trials):
        idx = rng.choice(len(Xs), int(len(Xs) * sample_frac), replace=False)
        sub = KMeans(k, n_init=10, random_state=42).fit_predict(Xs[idx])
        scores.append(adjusted_rand_score(base[idx], sub))
    m = np.mean(scores)
    print(f"K={k} 稳定性 ARI = {m:.4f} ± {np.std(scores):.4f}" +
          ("（稳定）" if m > 0.75 else "（不稳定，结论需谨慎）"))
    return m

# ══ 大数据：MiniBatchKMeans ════════════════
# mbk = MiniBatchKMeans(n_clusters=8, batch_size=1024, n_init=10, random_state=42)
```

## 复杂度

| 算法 | 训练时间 | 备注 |
|---|---|---|
| K-Means | O(n·k·d·iter) | 最快 |
| MiniBatchKMeans | O(batch·k·d·iter) | 百万级可用 |
| DBSCAN | O(n log n)（有索引）~ O(n²) | 高维退化 |
| 层次聚类 | O(n²)~O(n³) | n > 1 万很慢 |
| GMM | O(n·k·d²·iter) | 协方差为 full 时较慢 |

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 对比 | KB-ALGO-003 | KNN 有监督分类，K-Means 无监督聚类 |
| 前置 | KB-ALGO-010 | 高维数据应先降维再聚类 |
| 相关 | KB-CORE-007 | 必须标准化 |
| 相关 | KB-CORE-001 | 属于无监督学习范式 |

## 检索关键词

聚类, clustering, K-Means, K均值, k-means++, MiniBatchKMeans, DBSCAN, 密度聚类, HDBSCAN, OPTICS, 层次聚类, hierarchical clustering, 树状图, dendrogram, ward, 高斯混合模型, GMM, EM算法, 肘部法则, elbow method, 惯性, inertia, WCSS, 轮廓系数, silhouette, Calinski-Harabasz, Davies-Bouldin, 调整兰德指数, ARI, 用户分群, 簇画像, 无监督
