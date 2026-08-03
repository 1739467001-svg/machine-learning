---
id: KB-ALGO-007
title: 集成学习与随机森林
category: 经典算法
subcategory: 集成方法
tags: [监督学习, 集成学习, Bagging, 随机森林, 树模型, 特征重要性, 偏差方差]
difficulty: 中级
prerequisites: [KB-ALGO-006, KB-CORE-002]
related: [KB-ALGO-008, KB-CORE-006, KB-CORE-007]
applicable_tasks: [二分类, 多分类, 回归, 特征重要性分析, 异常检测]
data_types: [结构化表格]
api: sklearn.ensemble.RandomForestClassifier
updated: 2026-08-02
---

# 集成学习与随机森林

## 一句话定义

集成学习把多个弱模型组合成强模型；随机森林通过样本随机与特征随机训练大量互不相同的决策树并投票，用集体智慧抵消单棵树的高方差。

## 核心原理

### 三种集成范式

| 范式 | 机制 | 主要降低 | 代表 |
|---|---|---|---|
| **Bagging** | 并行训练多个模型，投票/平均 | **方差** | 随机森林、Extra Trees |
| **Boosting** | 串行训练，后者修正前者错误 | **偏差** | AdaBoost、GBDT、XGBoost |
| **Stacking** | 用元模型学习如何组合基模型输出 | 两者 | 竞赛常用 |

### 为什么 Bagging 能降方差

假设有 M 个模型，各自方差 `σ²`，两两相关系数 `ρ`，则平均后的方差为：

```
Var(平均) = ρσ² + (1-ρ)σ²/M
```

| 情形 | 结果 |
|---|---|
| M → ∞ | 方差降到 `ρσ²` |
| ρ → 0（模型完全不相关） | 方差降到接近 0 |
| ρ → 1（模型完全相同） | 方差不降 |

**结论：集成的收益取决于基模型之间的差异性。** 这直接解释了随机森林为什么要引入两重随机——差异性越大，`ρ` 越小，降方差效果越好。

### 随机森林的两重随机

**① 样本随机（Bootstrap）**：每棵树用有放回抽样得到的 n 个样本训练。
**② 特征随机**：每次分裂时只从随机选取的 `max_features` 个特征中挑最优。

**第②点是随机森林相对普通 Bagging 的关键改进**。若不做特征随机，所有树都会优先用最强的那个特征分裂，结构高度相似，`ρ` 很大，集成收益有限。

### 袋外估计（OOB）

Bootstrap 抽样中，每棵树平均有约 36.8% 的样本未被抽到（`(1-1/n)ⁿ → 1/e ≈ 0.368`），称为**袋外样本**。用这些样本评估该树，可得到**免费的泛化估计**，无需单独划分验证集。

设 `oob_score=True` 即可获得，在数据量小时尤其有价值。

### Extra Trees（极端随机树）

比随机森林更进一步：**分裂阈值也随机选**，而非搜索最优。

| | 随机森林 | Extra Trees |
|---|---|---|
| 分裂点 | 搜索最优 | **随机选** |
| 训练速度 | 中 | **更快** |
| 偏差 | 低 | 略高 |
| 方差 | 低 | **更低** |
| 默认 bootstrap | 是 | 否（用全部样本） |

噪声大的数据上 Extra Trees 有时更稳健。

### 特征重要性的两种计算方式

| 方式 | 原理 | 问题 | 何时用 |
|---|---|---|---|
| **不纯度下降**（默认） | 累加该特征带来的不纯度下降 | **偏向高基数特征**；在训练集上算 | 快速参考 |
| **排列重要性** | 打乱该特征看性能下降 | 慢；相关特征间会互相掩盖 | **可靠结论** |
| SHAP | 博弈论的贡献分配 | 计算成本高 | 需要样本级解释 |

**默认重要性的偏差有多严重**：加入一个纯随机的高基数特征（如随机 UUID），它的默认重要性可能排进前几名。这是实际项目中导致错误结论的常见来源。

### 随机森林的实践特性

| 特性 | 说明 |
|---|---|
| **超参数不敏感** | 树够多 + 默认 `max_features` 通常已接近最优，调参收益低 |
| **不需要标准化** | 树只看相对顺序 |
| **不会因树多而过拟合** | 增加 `n_estimators` 只会降方差，不会过拟合（边际收益递减） |
| **可并行** | 树之间独立，`n_jobs=-1` 线性加速 |
| **对异常值稳健** | 单个异常值只影响少数树 |
| **能处理缺失（部分实现）** | sklearn 需先填充；其他实现可原生处理 |

## 数学表述

| 符号 | 含义 |
|---|---|
| `M` | 基学习器数量 |
| `h_m(x)` | 第 m 个基学习器 |
| `ρ` | 基学习器间的相关系数 |

**回归**：`ŷ = (1/M) Σₘ h_m(x)`
**分类（软投票）**：`ŷ = argmax_c (1/M) Σₘ P_m(c|x)`

sklearn 的 `RandomForestClassifier` 用**软投票**（平均概率）而非硬投票，通常效果更好。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `n_estimators` | 树的数量 | 更稳，**不会过拟合**，但更慢 | 方差大 | 200–500；边际收益在 ~200 后递减 |
| `max_features` | 每次分裂考虑的特征数 | 树更相似，`ρ`↑，集成收益↓ | 更随机，偏差↑ | 分类 `"sqrt"`，回归 `1.0` 或 `0.3` |
| `max_depth` | 树深 | 更复杂 | 更简单 | **None**（让树长满，靠集成防过拟合） |
| `min_samples_leaf` | 叶最小样本 | 树更简单 | 树更复杂 | 1（分类）/ 5（回归）；噪声大时增大 |
| `bootstrap` | 是否有放回抽样 | — | — | True（关闭则无 OOB） |
| `oob_score` | 计算袋外估计 | — | — | True（免费的验证集） |
| `class_weight` | 类别权重 | — | — | 不平衡时 `"balanced_subsample"` |
| `n_jobs` | 并行度 | — | — | **-1** |
| `random_state` | 种子 | — | — | 固定 |

**关键认知**：随机森林中单棵树可以长满（`max_depth=None`），因为过拟合由集成来抵消。这与单棵决策树的用法完全相反。

## 适用条件

- **结构化表格数据的强基线**（几乎总是值得先试）
- 需要稳健、开箱即用、少调参的模型
- 需要特征重要性做初步分析
- 数据有噪声或异常值
- 中小规模数据（几千到几百万行）
- 需要 OOB 估计（数据少，不想再切验证集）

## 不适用条件

- **追求极致精度** → GBDT/LightGBM 通常高 1–3 个百分点
- **高维稀疏数据**（文本 TF-IDF）→ 线性模型更快更好
- **需要外推** → 树模型的叶子是常数，无法预测训练范围外的值
- **模型体积/推理延迟受限** → 数百棵树的模型可达数百 MB，推理比单模型慢
- **图像/文本等非结构化数据** → 用深度学习
- **需要在线增量学习** → 随机森林需重训

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 限制随机森林的 `max_depth` | 削弱了单树的表达力，集成本就能防过拟合 | 通常设 `None`；只在明显过拟合时限制 |
| 担心树多会过拟合 | 增加 `n_estimators` 只降方差 | 按计算预算设，200–500 足够 |
| 直接采信默认特征重要性 | 偏向高基数特征 | 用排列重要性验证 |
| 对随机森林做标准化 | 无效 | 省掉 |
| 不设 `n_jobs=-1` | 白白浪费多核 | 训练慢时先检查这个 |
| 用随机森林做时序外推 | 无法外推 | 用线性模型或先差分 |
| 用 OOB 分数当作测试分数 | OOB 是训练过程的一部分 | 仍需独立测试集 |
| 高相关特征下解读重要性 | 重要性被平摊或互相掩盖 | 先删冗余特征再看重要性 |

## 最小代码模板

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import (RandomForestClassifier, RandomForestRegressor,
                              ExtraTreesClassifier, IsolationForest)
from sklearn.inspection import permutation_importance
from sklearn.model_selection import cross_val_score

# ══ 标准配置：几乎不需要调参 ═══════════════
rf = RandomForestClassifier(
    n_estimators=300,
    max_depth=None,              # ★ 让树长满，靠集成防过拟合
    max_features="sqrt",         # 分类默认；回归常用 1.0 或 0.3
    min_samples_leaf=1,
    bootstrap=True,
    oob_score=True,              # ★ 免费的泛化估计
    class_weight=None,           # 不平衡时用 "balanced_subsample"
    n_jobs=-1,                   # ★ 用满 CPU
    random_state=42,
)
# rf.fit(X_tr, y_tr)
# print(f"训练 {rf.score(X_tr,y_tr):.4f} | OOB {rf.oob_score_:.4f} | 测试 {rf.score(X_te,y_te):.4f}")

# ══ n_estimators 的边际收益递减 ════════════
def plot_n_estimators_curve(X, y, max_trees=500, step=25):
    scores = []
    for n in range(step, max_trees + 1, step):
        m = RandomForestClassifier(n_estimators=n, oob_score=True,
                                   n_jobs=-1, random_state=42).fit(X, y)
        scores.append((n, m.oob_score_))
    for n, s in scores:
        print(f"n_estimators={n:4d}  OOB={s:.4f}")
    # 找到收益趋平的点
    arr = np.array([s for _, s in scores])
    gains = np.diff(arr)
    plateau = next((scores[i+1][0] for i, g in enumerate(gains) if g < 0.001), max_trees)
    print(f"\n收益趋平于 n_estimators ≈ {plateau}，再增加只是浪费计算")

# ══ 特征重要性：必须用排列重要性验证 ═══════
def robust_feature_importance(model, X_te, y_te, feature_names, n_repeats=10):
    default = pd.Series(model.feature_importances_, index=feature_names)
    perm = permutation_importance(model, X_te, y_te, n_repeats=n_repeats,
                                  random_state=42, n_jobs=-1, scoring="roc_auc")
    result = pd.DataFrame({
        "默认重要性": default,
        "排列重要性": perm.importances_mean,
        "排列标准差": perm.importances_std,
    }).sort_values("排列重要性", ascending=False)

    # 排列重要性 ≤ 0 的特征基本是噪声
    noise = result[result["排列重要性"] <= 0]
    print(result.head(15).round(5).to_string())
    if len(noise):
        print(f"\n{len(noise)} 个特征排列重要性 ≤ 0（对预测无贡献甚至有害），"
              f"可考虑删除: {list(noise.index[:8])}")
    return result

# ══ 演示默认重要性的高基数偏好 ═════════════
def demo_importance_bias(X, y, feature_names):
    """加入一个纯随机的高基数特征，看它在两种重要性中的排名。"""
    rng = np.random.default_rng(0)
    X_aug = np.column_stack([X, rng.random(len(y))])       # 纯噪声，取值全不同
    names = list(feature_names) + ["随机噪声特征"]
    m = RandomForestClassifier(n_estimators=200, n_jobs=-1, random_state=42).fit(X_aug, y)

    default_rank = pd.Series(m.feature_importances_, index=names).rank(ascending=False)
    perm = permutation_importance(m, X_aug, y, n_repeats=10, random_state=42, n_jobs=-1)
    perm_rank = pd.Series(perm.importances_mean, index=names).rank(ascending=False)
    print(f"纯噪声特征在默认重要性中排名: {int(default_rank['随机噪声特征'])}/{len(names)}")
    print(f"纯噪声特征在排列重要性中排名: {int(perm_rank['随机噪声特征'])}/{len(names)}")
    # 默认重要性通常把它排得偏前 —— 这就是高基数偏好

# ══ Extra Trees：更快、方差更低 ════════════
et = ExtraTreesClassifier(n_estimators=300, max_features="sqrt",
                          n_jobs=-1, random_state=42)
# 噪声大的数据上有时优于随机森林，值得作为对照组

# ══ Isolation Forest：无监督异常检测 ═══════
def detect_anomalies(X, contamination=0.05):
    iso = IsolationForest(n_estimators=200, contamination=contamination,
                          n_jobs=-1, random_state=42)
    pred = iso.fit_predict(X)                  # -1 异常, 1 正常
    scores = iso.score_samples(X)              # 越小越异常
    print(f"检出异常 {(pred == -1).sum()}/{len(X)}")
    return pred, scores

# ══ 类别不平衡 ═════════════════════════════
rf_balanced = RandomForestClassifier(
    n_estimators=300, class_weight="balanced_subsample",   # 每棵树内部重新加权
    n_jobs=-1, random_state=42)
```

## 复杂度

| 操作 | 时间 | 空间 |
|---|---|---|
| 训练 | O(M · n · d' · log n)，`d'=max_features`；**可并行** | O(M · 树大小) |
| 预测 | O(M · depth) | — |

**模型体积是实际约束**：300 棵满深度的树在几十万样本上可达数百 MB。生产环境需权衡 `n_estimators` 与 `max_depth`。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-ALGO-006 | 基学习器是决策树 |
| 前置 | KB-CORE-002 | Bagging 的作用是降方差 |
| 对比 | KB-ALGO-008 | Bagging 并行降方差 vs Boosting 串行降偏差 |
| 相关 | KB-CORE-007 | 特征重要性用于特征选择 |

## 检索关键词

集成学习, ensemble learning, Bagging, 装袋, 自助采样, bootstrap, 随机森林, random forest, Extra Trees, 极端随机树, 袋外估计, OOB, out-of-bag, 特征随机, max_features, 软投票, soft voting, 特征重要性, feature importance, 排列重要性, permutation importance, 高基数偏好, Isolation Forest, 孤立森林, 异常检测, Stacking, 堆叠
