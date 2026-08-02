---
id: KB-CORE-008
title: 超参数调优
category: 核心概念
subcategory: 调参方法
tags: [超参数调优, 网格搜索, 随机搜索, 贝叶斯优化, Optuna, 嵌套交叉验证]
difficulty: 中级
prerequisites: [KB-CORE-006]
related: [KB-CORE-002, KB-CORE-007, KB-ALGO-008, KB-ENG-002]
applicable_tasks: [二分类, 多分类, 回归]
data_types: [结构化表格, 图像, 文本]
api: sklearn.model_selection.RandomizedSearchCV
updated: 2026-08-02
---

# 超参数调优

## 一句话定义

超参数调优在训练前设定的配置空间中搜索使验证性能最优的组合——它是模型优化流程中优先级较低的一环，通常只带来 1%–3% 的提升。

## 核心原理

### 参数 vs 超参数

| | 参数 Parameter | 超参数 Hyperparameter |
|---|---|---|
| 来源 | 训练中由数据学出 | 训练前人为设定 |
| 例子 | 线性回归的权重、神经网络的 W/b | 学习率、树深度、正则强度、K 值 |
| 优化方式 | 梯度下降等 | 搜索 + 验证集评估 |

### 三种搜索策略

| 方法 | 原理 | 优点 | 缺点 | 适用 |
|---|---|---|---|---|
| **网格搜索** | 穷举所有组合 | 保证找到网格内最优 | 组合数指数爆炸 | 参数 ≤ 3 个 |
| **随机搜索** | 从分布中随机采样 N 组 | 高维时效率远高于网格 | 不保证最优 | **通用首选** |
| **贝叶斯优化** | 用历史结果建代理模型指导采样 | 采样效率最高 | 需额外库；难并行 | 单次训练很慢时 |

**为什么随机搜索常优于网格搜索**：高维超参空间中，大多数超参数其实不重要。网格搜索会在不重要的维度上重复浪费试验，而随机搜索在每个重要维度上都能获得 N 个不同取值。

```
网格搜索 3×3=9 次试验          随机搜索 9 次试验
重要参数只试了 3 个不同值       重要参数试了 9 个不同值
   ●  ●  ●                        ●    ●
   ●  ●  ●                      ●        ●
   ●  ●  ●                        ●  ●  ●
   └──────► 重要参数               └──────► 重要参数
```

### 贝叶斯优化的工作方式

```
① 用已有的 (超参数, 分数) 数据拟合一个代理模型（如 TPE 或高斯过程）
② 用采集函数（Acquisition Function）平衡"探索未知区域"与"利用已知好区域"
③ 选出下一组最有希望的超参数，评估，回到 ①
```

Optuna 使用 TPE（Tree-structured Parzen Estimator），并支持**剪枝（Pruning）**——在训练中途发现这组参数明显不行就提前终止，节省大量时间。

### 调参的三条纪律

**纪律一：先建立基线。** 默认参数的分数是参照系。如果调了 3 小时只提升 0.2%，说明瓶颈不在超参数，而在特征或数据。

**纪律二：优先级低于数据与特征。**

```
数据质量 > 数据量 > 特征工程 > 模型选择 > 超参数调优 > 模型融合
```

**纪律三：警惕在验证集上过拟合。** 试了 500 组参数后，最好的那组可能只是运气好。搜索次数越多，"验证集最优"与"真实最优"的差距越大。

### 防止调参过拟合的手段

| 手段 | 说明 |
|---|---|
| **嵌套交叉验证** | 内层调参、外层评估，得到无偏的性能估计 |
| **保留独立测试集** | 最终只在测试集上确认一次 |
| **限制搜索次数** | 50–100 次通常足够 |
| **重复交叉验证** | `RepeatedStratifiedKFold` 降低划分随机性 |
| **看标准差** | 优先选 `mean` 高且 `std` 小的组合 |

### 分阶段调参策略（实践推荐）

```
阶段1：粗调（大学习率，宽范围随机搜索 30–50 次）
        → 定位重要参数的量级
阶段2：精调（在最优区域附近缩小范围，再搜 30–50 次）
        → 微调具体值
阶段3：最终模型（学习率减小 + 树数量/轮数增加 + 早停）
        → 换取最后 0.5% 的提升
```

### 各模型的调参优先级

| 模型 | ★★★ 首先调 | ★★ 其次 | ★ 最后 |
|---|---|---|---|
| **LightGBM/XGBoost** | `learning_rate` + 早停轮数、`num_leaves`/`max_depth` | `min_child_samples`、`subsample`、`colsample_bytree` | `reg_alpha`、`reg_lambda` |
| **随机森林** | `n_estimators`（够大即可）、`max_features` | `min_samples_leaf`、`max_depth` | `criterion` |
| **逻辑回归/线性** | `C` 或 `alpha` | `penalty`（l1/l2/elasticnet） | `solver` |
| **SVM** | `C`、`gamma` | `kernel` | `degree` |
| **KNN** | `n_neighbors` | `weights`、`metric` | `p` |
| **神经网络** | `learning_rate`、批大小 | 网络宽度/深度、`weight_decay` | Dropout 率、调度器参数 |

**重要经验**：`learning_rate` 与 `n_estimators`/`epochs` 强耦合——学习率减半时树数量/轮数大致需要翻倍。不要独立搜索这两个参数，应固定其一（用早停自动决定 `n_estimators`）。

## 数学表述

超参数优化问题：

```
λ* = argmax_{λ ∈ Λ}  E_{D_val} [ Score( A_λ(D_train), D_val ) ]
```

| 符号 | 含义 |
|---|---|
| `λ` | 超参数组合 |
| `Λ` | 搜索空间 |
| `A_λ` | 用超参数 λ 配置的学习算法 |
| `Score` | 验证指标 |

**搜索空间的采样分布选择**：

| 参数类型 | 分布 | 理由 |
|---|---|---|
| 学习率、正则强度 | **对数均匀** `loguniform(1e-5, 1e-1)` | 跨数量级，关心相对倍数而非绝对差 |
| 树的数量、层数 | 整数均匀 `randint(50, 500)` | 线性尺度有意义 |
| 采样比例 | 均匀 `uniform(0.6, 0.4)` | 范围有界 |
| 类别型选项 | 离散均匀 | — |

**对数均匀是关键**：学习率从 0.001 到 0.01 的变化，与从 0.01 到 0.1 的变化，重要性相当。用线性均匀采样会让 90% 的样本落在 0.01–0.1 区间，浪费试验。

## 关键参数

| 参数 | 所属 | 作用 | 推荐值 |
|---|---|---|---|
| `n_iter` | RandomizedSearchCV | 采样组数 | 50 ~ 100 |
| `n_trials` | Optuna | 试验次数 | 50 ~ 200 |
| `cv` | 所有搜索器 | 交叉验证折数 | 5（3 折用于慢模型） |
| `scoring` | 所有搜索器 | 优化目标 | 与业务指标一致；不平衡用 `roc_auc`/`average_precision` |
| `n_jobs` | 所有搜索器 | 并行度 | -1（用全部核心） |
| `refit` | 所有搜索器 | 是否用最优参数在全量数据重训 | True |
| `random_state` | 所有搜索器 | 随机种子 | 固定值 |
| `pruner` | Optuna | 提前终止差的试验 | `MedianPruner` |

## 适用条件

- 已完成特征工程且效果达到瓶颈
- 模型对超参数敏感（GBDT、SVM、神经网络）
- 有足够计算资源与时间
- 已有可靠的交叉验证方案

## 不适用条件

- **特征工程未做时不要调参**。收益差一个数量级。
- **数据量极小时调参意义有限**。验证集噪声大于超参数带来的差异，容易调出噪声。
- **不要在没有独立测试集时大规模搜索**。会严重高估模型性能。
- **随机森林对超参数不敏感**。树够多（200+）+ 默认 `max_features` 通常已接近最优，调参收益很低。
- **不要用测试集作为调参的评估目标**。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 用测试集调参 | 测试集失去无偏性 | 用验证集或交叉验证 |
| 预处理不放 Pipeline 就交叉验证 | 每折都会泄漏 | 全流程包进 Pipeline |
| 学习率用线性均匀采样 | 90% 样本集中在大值区 | 用对数均匀 `loguniform` |
| 同时独立搜索 lr 与 n_estimators | 二者强耦合 | 固定 lr，用早停定 n_estimators |
| 搜索几百次后直接采用最优 | 可能是在验证集上过拟合 | 嵌套 CV 或独立测试集确认 |
| 只看均值选最优组合 | 可能极不稳定 | 同时看标准差 |
| 调参前不做基线 | 无法判断提升是否值得 | 先记录默认参数的分数 |
| 调参时不记录实验 | 第 30 次时不记得前面试过什么 | 用 Optuna study 或实验记录（见 KB-ENG-002） |

## 最小代码模板

```python
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform, loguniform
from sklearn.model_selection import (RandomizedSearchCV, GridSearchCV,
                                     cross_val_score, StratifiedKFold)
from sklearn.pipeline import Pipeline

# ══ 第一步：建立基线（必做）═════════════════
def baseline_score(model, X, y, cv=5, scoring="roc_auc"):
    s = cross_val_score(model, X, y, cv=cv, scoring=scoring, n_jobs=-1)
    print(f"基线（默认参数）{scoring} = {s.mean():.4f} ± {s.std():.4f}")
    return s.mean()

# ══ 随机搜索：通用首选 ═════════════════════
def tune_lightgbm(X, y, n_iter=60, cv=5, scoring="roc_auc", random_state=42):
    import lightgbm as lgb
    param_dist = {
        # ★ 学习率用对数均匀
        "learning_rate":     loguniform(1e-3, 3e-1),
        "n_estimators":      randint(100, 1000),
        "num_leaves":        randint(15, 128),
        "max_depth":         randint(3, 12),
        "min_child_samples": randint(5, 100),
        "subsample":         uniform(0.6, 0.4),      # 0.6 ~ 1.0
        "colsample_bytree":  uniform(0.6, 0.4),
        "reg_alpha":         loguniform(1e-8, 10),
        "reg_lambda":        loguniform(1e-8, 10),
    }
    search = RandomizedSearchCV(
        lgb.LGBMClassifier(random_state=random_state, verbose=-1, n_jobs=1),
        param_distributions=param_dist,
        n_iter=n_iter,
        cv=StratifiedKFold(cv, shuffle=True, random_state=random_state),
        scoring=scoring, n_jobs=-1, random_state=random_state,
        return_train_score=True, verbose=1,
    )
    search.fit(X, y)
    print(f"最优 {scoring} = {search.best_score_:.4f}")
    print("最优参数:", {k: (round(v, 5) if isinstance(v, float) else v)
                        for k, v in search.best_params_.items()})

    # 看 Top5，判断哪些参数真正重要
    res = pd.DataFrame(search.cv_results_)
    cols = ["mean_test_score", "std_test_score", "mean_train_score"] + \
           [c for c in res.columns if c.startswith("param_")]
    print("\nTop 5 组合:")
    print(res.nlargest(5, "mean_test_score")[cols].to_string(index=False))
    return search

# ══ Optuna：带剪枝的贝叶斯优化 ═════════════
def tune_with_optuna(X, y, n_trials=100, cv=5):
    import optuna, lightgbm as lgb
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    def objective(trial):
        params = {
            "learning_rate":     trial.suggest_float("learning_rate", 1e-3, 3e-1, log=True),
            "n_estimators":      trial.suggest_int("n_estimators", 100, 1000),
            "num_leaves":        trial.suggest_int("num_leaves", 15, 128),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample":         trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree":  trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha":         trial.suggest_float("reg_alpha", 1e-8, 10, log=True),
            "reg_lambda":        trial.suggest_float("reg_lambda", 1e-8, 10, log=True),
        }
        model = lgb.LGBMClassifier(**params, random_state=42, verbose=-1, n_jobs=-1)
        return cross_val_score(model, X, y, cv=cv, scoring="roc_auc").mean()

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
        pruner=optuna.pruners.MedianPruner(),
    )
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)

    print(f"最优分数 {study.best_value:.4f}")
    print("最优参数:", study.best_params)
    # ★ Optuna 的杀手锏：告诉你下次该重点调哪些参数
    print("\n参数重要性:")
    for k, v in optuna.importance.get_param_importances(study).items():
        print(f"  {k:22s} {v:.4f}")
    return study

# ══ 嵌套交叉验证：得到无偏的性能估计 ════════
def nested_cv(model, param_dist, X, y, outer_splits=5, inner_splits=3, n_iter=30):
    """内层调参、外层评估。耗时是普通 CV 的 n_iter × inner 倍，但估计无偏。"""
    outer = StratifiedKFold(outer_splits, shuffle=True, random_state=42)
    scores = []
    for fold, (tr, te) in enumerate(outer.split(X, y), 1):
        search = RandomizedSearchCV(
            model, param_dist, n_iter=n_iter,
            cv=StratifiedKFold(inner_splits, shuffle=True, random_state=42),
            scoring="roc_auc", n_jobs=-1, random_state=42)
        search.fit(X.iloc[tr] if hasattr(X, "iloc") else X[tr], y[tr])
        s = search.score(X.iloc[te] if hasattr(X, "iloc") else X[te], y[te])
        scores.append(s)
        print(f"外层第 {fold} 折: 内层最优 {search.best_score_:.4f} → 外层 {s:.4f}")
    print(f"\n无偏估计: {np.mean(scores):.4f} ± {np.std(scores):.4f}")
    return np.array(scores)
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-CORE-006 | 调参依赖可靠的交叉验证 |
| 相关 | KB-CORE-002 | 超参数控制模型复杂度 |
| 相关 | KB-CORE-007 | 特征工程优先级高于调参 |
| 相关 | KB-ENG-002 | 调参过程必须有实验记录 |
| 应用 | KB-ALGO-008 | GBDT 是最需要调参的常用模型 |

## 检索关键词

超参数, hyperparameter, 调参, tuning, 网格搜索, grid search, GridSearchCV, 随机搜索, random search, RandomizedSearchCV, 贝叶斯优化, bayesian optimization, Optuna, TPE, 高斯过程, 剪枝, pruning, 嵌套交叉验证, nested cv, 对数均匀, loguniform, 搜索空间, search space, 参数重要性, param importance, 验证集过拟合, 调参过拟合
