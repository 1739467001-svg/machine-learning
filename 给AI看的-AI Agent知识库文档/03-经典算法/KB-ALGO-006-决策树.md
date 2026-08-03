---
id: KB-ALGO-006
title: 决策树
category: 经典算法
subcategory: 树模型
tags: [监督学习, 分类, 回归, 树模型, 基尼不纯度, 信息增益, 可解释性, 过拟合]
difficulty: 入门
prerequisites: [KB-CORE-001, KB-MATH-005]
related: [KB-ALGO-007, KB-ALGO-008, KB-CORE-002, KB-CORE-005]
applicable_tasks: [二分类, 多分类, 回归, 特征重要性分析]
data_types: [结构化表格]
api: sklearn.tree.DecisionTreeClassifier
updated: 2026-08-02
---

# 决策树

## 一句话定义

决策树通过递归地用单个特征的阈值切分数据，把样本引导到越来越"纯"的叶子节点，是唯一能被非技术人员直接读懂的主流模型。

## 核心原理

### 结构

```
              年收入 > 5万？
              ╱          ╲
           是╱            ╲否
           ╱                ╲
    信用分 > 700?          拒绝
     ╱      ╲
   是╱        ╲否
   ╱            ╲
 批准        人工审核
```

每个内部节点是一个"特征 + 阈值"的判断，每个叶子给出预测。从根到叶的一条路径就是一条可读的规则。

### 分裂准则

**目标**：选择使子节点"不纯度"下降最多的特征与切分点。

| 准则 | 公式 | 任务 | 特点 |
|---|---|---|---|
| **基尼不纯度** | `1 - Σpᵢ²` | 分类 | **sklearn 默认**，计算快 |
| **信息熵** | `-Σpᵢ log pᵢ` | 分类 | 理论优雅，含 log 稍慢 |
| **MSE** | `Σ(y-ȳ)²/n` | 回归 | 默认 |
| **MAE** | `Σ\|y-ȳ\|/n` | 回归 | 抗异常值但慢 |

**基尼与熵的实践差异极小**（通常 < 0.5% 准确率），用默认的基尼即可。

### 贪心分裂

决策树用**贪心策略**：每一步只选当前最优的分裂，不回溯。这不保证全局最优树（找全局最优树是 NP-hard），但计算可行且效果良好。

### 轴平行切分的局限

决策树只能做垂直于坐标轴的切分：

```
真实边界是对角线时：       决策树必须用阶梯逼近：
   ╲  ○ ○                    ┌─┐ ○ ○
  ● ╲  ○                   ● └┐└─┐
  ●  ●╲                    ●  ●└┐└
```

**后果**：对角线型的决策边界需要很多层才能逼近，效率低。这类问题上线性模型或 SVM 更合适。

### 极易过拟合

不加限制的决策树会一直分裂到每个叶子只有一个样本，**训练准确率 100%，测试惨不忍睹**。这是决策树最重要的特性——所有实用配置都围绕限制树的生长。

### 剪枝与预剪枝参数

| 参数 | 机制 | 影响 |
|---|---|---|
| **`max_depth`** | 限制最大深度 | **最重要**，直接控制复杂度 |
| **`min_samples_split`** | 节点至少多少样本才分裂 | 防止在小样本上分裂 |
| **`min_samples_leaf`** | 叶子至少多少样本 | 防止产生极小叶子 |
| `max_leaf_nodes` | 最大叶子数 | 另一种复杂度控制 |
| `min_impurity_decrease` | 分裂需带来的最小不纯度下降 | 阻止无意义分裂 |
| **`ccp_alpha`** | 代价复杂度后剪枝 | **后剪枝**，通常优于纯预剪枝 |

### 特征重要性的陷阱

sklearn 默认的 `feature_importances_` 基于不纯度下降总量，存在**对高基数特征的系统性偏好**：

- 取值多的特征（如用户 ID、时间戳）有更多可能的切分点，更容易获得高不纯度下降
- 极端情况：用户 ID 能把每个样本分到独立叶子，重要性最高但毫无泛化价值

**可靠替代**：**排列重要性（Permutation Importance）**——在测试集上打乱某特征的值，看性能下降多少。它直接度量该特征对**预测**的贡献。

### 优缺点总结

| 优点 | 缺点 |
|---|---|
| **可解释性极强**（可视化后业务方能读懂） | **极易过拟合** |
| 不需要标准化 | **不稳定**：数据微小变化可能产生完全不同的树 |
| 自动处理特征交互 | **无法外推**（叶子预测是常数） |
| 天然支持类别特征与多分类 | 轴平行切分对角线边界效率低 |
| 对异常值不敏感 | 单棵树精度通常低于集成模型 |

**"不稳定"正是集成学习（随机森林）的动机**——把多棵不稳定的树平均起来反而稳定（见 KB-ALGO-007）。

## 数学表述

| 符号 | 含义 |
|---|---|
| `D` | 当前节点的样本集 |
| `pᵢ` | 类别 i 在节点中的比例 |
| `Dᵥ` | 按某特征切分后的子集 |

**基尼不纯度**：`Gini(D) = 1 - Σᵢ pᵢ²`

**信息增益**：

```
IG(D, A) = H(D) - Σᵥ (|Dᵥ|/|D|) · H(Dᵥ)
```

**代价复杂度剪枝（CCP）**：

```
R_α(T) = R(T) + α · |leaves(T)|
```

`α` 增大 → 惩罚叶子数 → 树被剪得更小。`α=0` 时不剪枝。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `max_depth` | 最大深度 | 过拟合 | 欠拟合 | 3–10；单树用 4–8 |
| `min_samples_split` | 分裂所需最小样本 | 树更简单 | 树更复杂 | 2–50 |
| `min_samples_leaf` | 叶节点最小样本 | 树更简单 | 树更复杂 | 1–50；**小数据建议 ≥5** |
| `max_features` | 每次分裂考虑的特征数 | 更充分搜索 | 更多随机性 | 单树用 None；森林用 `sqrt` |
| `criterion` | 不纯度度量 | — | — | `gini`（分类）/ `squared_error`（回归） |
| `ccp_alpha` | 后剪枝强度 | 树更小 | 树更大 | 用 `cost_complexity_pruning_path` 搜索 |
| `class_weight` | 类别权重 | — | — | 不平衡时 `"balanced"` |
| `random_state` | 随机种子 | — | — | **必须固定**（树不稳定） |

## 适用条件

- **需要向非技术人员解释决策逻辑**（金融风控、医疗辅助）
- 特征与标签有明显的阈值型关系
- 数据中混有数值与类别特征
- 作为随机森林/GBDT 的基学习器
- 快速了解数据中的主要规律（浅树作为探索工具）

## 不适用条件

- **追求最高预测精度** → 用随机森林或 GBDT，单树几乎总是更差
- **需要外推到训练范围之外** → 叶子预测是常数，无法外推（预测未来持续增长的趋势会失败）
- **决策边界平滑或呈对角线** → 需要很多层逼近，效率低
- **特征维度极高且稀疏**（如文本 TF-IDF）→ 线性模型更合适
- **数据量很小** → 极易过拟合，且树的结构不稳定

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 不限制深度就训练 | 训练准确率 100%，测试极差 | 设 `max_depth` 或 `ccp_alpha` |
| 对树模型做标准化 | 树只关心相对顺序，无任何效果 | 省掉这一步 |
| 直接用 `feature_importances_` 下结论 | 偏向高基数特征 | 用排列重要性验证 |
| 用单棵树追求精度 | 方差大、精度低 | 用随机森林/GBDT |
| 不固定 `random_state` | 树结构不稳定，结果不可复现 | 固定种子 |
| 用树预测持续增长的时序 | 无法外推 | 用线性模型或先做差分 |
| 认为可视化的规则就是因果 | 只是统计关联 | 因果结论需要专门方法 |

## 最小代码模板

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier, plot_tree, export_text
from sklearn.model_selection import cross_val_score, GridSearchCV
from sklearn.inspection import permutation_importance

# ══ 过拟合演示：为什么必须限制深度 ═════════
def demo_overfitting(X_tr, y_tr, X_te, y_te):
    print("max_depth  训练准确率  测试准确率  差距")
    for depth in [None, 2, 4, 6, 8, 12, 20]:
        t = DecisionTreeClassifier(max_depth=depth, random_state=42).fit(X_tr, y_tr)
        tr, te = t.score(X_tr, y_tr), t.score(X_te, y_te)
        flag = " ← 过拟合" if tr - te > 0.1 else ""
        print(f"{str(depth):>9}  {tr:10.4f}  {te:10.4f}  {tr-te:+.4f}{flag}")
# max_depth=None 时训练准确率 1.0000，测试明显更低

# ══ 后剪枝：通常优于纯预剪枝 ═══════════════
def tune_with_pruning(X_tr, y_tr, X_te, y_te):
    base = DecisionTreeClassifier(random_state=42)
    path = base.cost_complexity_pruning_path(X_tr, y_tr)
    alphas = path.ccp_alphas[:-1]                # 最后一个会剪成单节点
    alphas = alphas[alphas > 0]

    scores = []
    for a in alphas[::max(1, len(alphas) // 30)]:      # 采样避免过多
        t = DecisionTreeClassifier(ccp_alpha=a, random_state=42)
        s = cross_val_score(t, X_tr, y_tr, cv=5).mean()
        scores.append((a, s))
    best_alpha, best_score = max(scores, key=lambda x: x[1])
    print(f"最优 ccp_alpha = {best_alpha:.6f}, CV 准确率 = {best_score:.4f}")

    final = DecisionTreeClassifier(ccp_alpha=best_alpha, random_state=42).fit(X_tr, y_tr)
    print(f"剪枝后叶子数 {final.get_n_leaves()}, 深度 {final.get_depth()}, "
          f"测试准确率 {final.score(X_te, y_te):.4f}")
    return final

# ══ 可解释性：导出规则文本 ═════════════════
def explain_tree(tree, feature_names, class_names=None, max_depth=3):
    print(export_text(tree, feature_names=list(feature_names), max_depth=max_depth))
    plt.figure(figsize=(20, 10))
    plot_tree(tree, feature_names=feature_names, class_names=class_names,
              filled=True, rounded=True, fontsize=9, max_depth=max_depth)
    plt.tight_layout()

# ══ 特征重要性：默认 vs 排列 ═══════════════
def compare_importances(model, X_te, y_te, feature_names, n_repeats=10):
    """默认重要性偏向高基数特征，排列重要性更可靠。"""
    default_imp = pd.Series(model.feature_importances_, index=feature_names)
    perm = permutation_importance(model, X_te, y_te, n_repeats=n_repeats,
                                  random_state=42, n_jobs=-1)
    perm_imp = pd.Series(perm.importances_mean, index=feature_names)

    cmp = pd.DataFrame({
        "默认重要性": default_imp,
        "默认排名": default_imp.rank(ascending=False).astype(int),
        "排列重要性": perm_imp,
        "排列排名": perm_imp.rank(ascending=False).astype(int),
    }).sort_values("排列重要性", ascending=False)
    cmp["排名差异"] = (cmp["默认排名"] - cmp["排列排名"]).abs()

    print(cmp.head(15).round(4).to_string())
    big_diff = cmp[cmp["排名差异"] > 3]
    if len(big_diff):
        print(f"\n⚠ {len(big_diff)} 个特征两种方法排名差异 > 3，"
              f"默认重要性可能被高基数特征误导：{list(big_diff.index[:5])}")
    return cmp

# ══ 完整调参 ═══════════════════════════════
grid = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    {"max_depth": [3, 4, 5, 6, 8, 10, None],
     "min_samples_leaf": [1, 5, 10, 20, 50],
     "min_samples_split": [2, 10, 20],
     "criterion": ["gini", "entropy"],
     "class_weight": [None, "balanced"]},
    cv=5, scoring="f1_macro", n_jobs=-1)
# grid.fit(X_tr, y_tr); print(grid.best_params_)
```

## 复杂度

| 操作 | 时间 |
|---|---|
| 训练 | O(n · d · log n) |
| 预测 | O(depth) ≈ O(log n) |

预测极快——从根走到叶只需几次比较。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-005 | 信息增益基于熵 |
| 推广 | KB-ALGO-007 | 随机森林 = 多棵树的 Bagging |
| 推广 | KB-ALGO-008 | GBDT = 多棵树的 Boosting |
| 相关 | KB-CORE-002 | 深度是复杂度的直接旋钮 |
| 相关 | KB-CORE-005 | 剪枝是树模型的正则化 |
| 对比 | KB-ALGO-001 | 线性模型可外推，树不能 |

## 检索关键词

决策树, decision tree, CART, ID3, C4.5, 基尼不纯度, gini impurity, 信息熵, entropy, 信息增益, information gain, 分裂准则, splitting criterion, 剪枝, pruning, 预剪枝, 后剪枝, 代价复杂度剪枝, ccp_alpha, max_depth, min_samples_leaf, 特征重要性, feature importance, 排列重要性, permutation importance, 可解释性, interpretability, 过拟合, 轴平行切分, 外推
