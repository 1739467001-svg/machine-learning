---
id: KB-ALGO-008
title: 梯度提升树 GBDT / XGBoost / LightGBM
category: 经典算法
subcategory: 集成方法
tags: [监督学习, 集成学习, Boosting, GBDT, XGBoost, LightGBM, CatBoost, 早停, 调参]
difficulty: 中级
prerequisites: [KB-ALGO-006, KB-ALGO-007, KB-CORE-004]
related: [KB-CORE-008, KB-CORE-007, KB-CORE-006]
applicable_tasks: [二分类, 多分类, 回归, 特征重要性分析]
data_types: [结构化表格]
api: lightgbm.LGBMClassifier
updated: 2026-08-02
---

# 梯度提升树 GBDT / XGBoost / LightGBM

## 一句话定义

梯度提升串行训练一系列决策树，每棵新树拟合前面所有树的残差（负梯度），是当前结构化表格数据上精度最高的通用方法。

## 核心原理

### Boosting 的思想

```
第1棵树预测房价 → 差了 20 万（残差）
第2棵树专门预测这个残差 → 又差了 5 万
第3棵树预测剩下的 5 万 → ...
最终预测 = 所有树的预测之和（每棵乘以学习率）
```

**"梯度"提升的含义**：新树拟合的不是简单残差，而是损失函数关于当前预测的**负梯度**。对 MSE 而言负梯度恰好等于残差；对其他损失（如交叉熵）则是更一般的形式。这使框架能适配任意可导损失。

### Bagging vs Boosting

| | Bagging（随机森林） | Boosting（GBDT） |
|---|---|---|
| 训练 | **并行**，树之间独立 | **串行**，依赖前面的结果 |
| 每棵树 | 深（完全生长） | **浅**（3–8 层） |
| 主要降低 | **方差** | **偏差** |
| 过拟合风险 | 低 | **较高，必须早停** |
| 调参难度 | 低 | **高** |
| 典型精度 | 稳健 | **调好后更高（+1~3%）** |
| 树的数量增加 | 只会更稳 | **可能过拟合** |

**关键差异**：随机森林增加树数只降方差；GBDT 增加树数会持续降低训练误差，**超过某点后开始过拟合**。这就是早停必不可少的原因。

### 三大实现对比

| 库 | 核心创新 | 速度 | 内存 | 特色 |
|---|---|---|---|---|
| `sklearn.GradientBoosting` | 原始实现 | 慢 | 中 | 教学用 |
| **XGBoost** | 二阶泰勒展开、正则项、近似分裂查找 | 快 | 中 | 竞赛经典、生态成熟 |
| **LightGBM** | 直方图算法、**按叶生长**、GOSS、EFB | **最快** | **最省** | **大数据首选** |
| **CatBoost** | 有序提升防目标泄漏、原生类别特征 | 中 | 中 | 类别特征多时最省心 |

### 按层生长 vs 按叶生长

```
按层生长（XGBoost 默认）：      按叶生长（LightGBM）：
      ●                              ●
    ╱   ╲                          ╱   ╲
   ●     ●        每层全展开       ●     ●
  ╱ ╲   ╱ ╲                      ╱ ╲
 ●   ● ●   ●                    ●   ●    只分裂增益最大的叶子
                                    ╱ ╲
                                   ●   ●
```

**按叶生长在同样叶子数下损失更低**，但更容易过拟合，因此 LightGBM 用 `num_leaves` 而非 `max_depth` 作为主要复杂度控制参数。

**重要约束**：`num_leaves` 应显著小于 `2^max_depth`，否则失去按叶生长的优势且易过拟合。

### 早停：Boosting 的生命线

```
AUC
 │        ╭────────╮ 验证集（会回落）
 │      ╱           ╲___
 │    ╱     ↑最佳轮数
 │  ╱  ╱‾‾‾‾‾‾‾‾‾‾‾‾‾ 训练集（持续上升）
 │ ╱ ╱
 └──────────────────────► 迭代轮数
```

标准做法：`n_estimators` 设很大（如 5000），用 `early_stopping_rounds` 让模型自动找到最佳轮数。**不用早停的 Boosting 几乎必然过拟合。**

### 调参优先级

| 优先级 | 参数 | 说明 |
|---|---|---|
| **★★★** | `learning_rate` + 早停轮数 | 二者强耦合；lr 减半则轮数约翻倍 |
| **★★★** | `num_leaves`（LGB）/ `max_depth`（XGB） | 主要复杂度旋钮 |
| ★★ | `min_child_samples` / `min_child_weight` | 叶子最小样本，防止在噪声上分裂 |
| ★★ | `subsample` + `colsample_bytree` | 行/列采样，增加随机性 |
| ★ | `reg_alpha` / `reg_lambda` | L1/L2 正则 |

**分阶段策略**：用较大 lr（0.1）快速定位其他参数 → 最后把 lr 降到 0.01–0.05 并增加轮数做最终模型。

### 类别特征处理

| 库 | 方式 |
|---|---|
| XGBoost | 需先编码（推荐目标编码或独热） |
| **LightGBM** | 传 `categorical_feature` 参数，原生按类别分组分裂 |
| **CatBoost** | 原生支持，用有序目标统计防泄漏 |

**LightGBM 的类别特征处理常优于独热编码**，尤其在高基数类别上。

### 缺失值

XGBoost/LightGBM **原生支持 NaN**：训练时学习"缺失值该走左分支还是右分支"。**不要手动填充**——手动填充反而丢失了"缺失"这个信息，效果通常更差。

## 数学表述

| 符号 | 含义 |
|---|---|
| `F_m(x)` | 前 m 棵树的累积预测 |
| `h_m(x)` | 第 m 棵树 |
| `η` | 学习率（shrinkage） |
| `gᵢ, hᵢ` | 一阶、二阶梯度 |

**加法模型**：

```
F_m(x) = F_{m-1}(x) + η · h_m(x)
```

**GBDT 的拟合目标**（负梯度）：

```
rᵢ = -[ ∂L(yᵢ, F(xᵢ)) / ∂F(xᵢ) ]_{F = F_{m-1}}
```

**XGBoost 的二阶近似目标**：

```
Obj ≈ Σᵢ [ gᵢ·h_m(xᵢ) + ½hᵢ·h_m(xᵢ)² ] + Ω(h_m)
Ω(h) = γT + ½λ Σⱼ wⱼ²        T=叶子数, wⱼ=叶子权重
```

**叶子最优权重与分裂增益**：

```
wⱼ* = -Gⱼ / (Hⱼ + λ)

Gain = ½ [ G_L²/(H_L+λ) + G_R²/(H_R+λ) - (G_L+G_R)²/(H_L+H_R+λ) ] - γ
```

`γ` 是分裂的最小增益门槛——增益小于 γ 就不分裂，这是 XGBoost 内建的预剪枝。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `learning_rate` | 每棵树的贡献 | 收敛快但易过拟合 | 更稳但需更多树 | 0.01–0.1；最终模型 0.01–0.05 |
| `n_estimators` | 树的数量 | 可能过拟合 | 欠拟合 | **设大（1000–5000）+ 早停** |
| `num_leaves` (LGB) | 叶子数 | 过拟合 | 欠拟合 | 15–255；**必须 < 2^max_depth** |
| `max_depth` (XGB) | 树深 | 过拟合 | 欠拟合 | 3–10 |
| `min_child_samples` (LGB) | 叶最小样本 | 更保守 | 更激进 | 5–100；数据少时增大 |
| `min_child_weight` (XGB) | 叶最小 hessian 和 | 更保守 | 更激进 | 1–10 |
| `subsample` | 行采样比例 | 更贴合数据 | 更随机 | 0.6–1.0 |
| `colsample_bytree` | 列采样比例 | — | 更随机 | 0.6–1.0 |
| `reg_alpha` / `reg_lambda` | L1 / L2 | 更简单 | 更复杂 | 0–10（对数搜索） |
| `early_stopping_rounds` | 早停耐心 | 训练更久 | 可能过早停 | 50–100 |
| `scale_pos_weight` | 正类权重 | — | — | `n_neg/n_pos`（不平衡时） |

## 适用条件

- **结构化表格数据的首选**（分类与回归）
- 追求最高精度且愿意投入调参时间
- 特征数中等（几十到几千）
- 存在复杂的非线性关系与特征交互
- 有缺失值（原生支持）
- 有高基数类别特征（LightGBM/CatBoost）

## 不适用条件

- **图像、音频、原始文本** → 用深度学习
- **需要外推** → 树模型无法预测训练范围外的值
- **极高维稀疏数据**（百万维 TF-IDF）→ 线性模型更快更好
- **需要在线增量学习** → 需重训
- **需要极致可解释性** → 数百棵树无法直接读懂（需借助 SHAP）
- **数据量极小（< 几百行）** → 容易过拟合，随机森林或线性模型更稳
- **不愿调参** → 随机森林开箱即用，GBDT 需要调

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 不用早停 | 几乎必然过拟合 | `n_estimators` 设大 + `early_stopping_rounds` |
| 早停用测试集做 eval_set | 测试集泄漏 | 单独切一份验证集 |
| 独立搜索 lr 与 n_estimators | 二者强耦合 | 固定 lr，用早停定轮数 |
| LightGBM 中 `num_leaves` 设得过大 | 按叶生长下极易过拟合 | 保持 `num_leaves < 2^max_depth` |
| 手动填充缺失值 | 丢失"缺失"本身的信息 | 直接传 NaN |
| 对 GBDT 做标准化 | 无效 | 省掉 |
| 类别特征一律独热 | 高基数时维度爆炸 | 用 LightGBM 的 `categorical_feature` |
| 认为 GBDT 一定优于随机森林 | 调参不当时可能更差 | 两个都试，用 CV 比较 |
| 用 `feature_importances_` 下结论 | 有偏好且不稳定 | 用 SHAP 或排列重要性 |

## 最小代码模板

```python
import numpy as np
import lightgbm as lgb
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.metrics import roc_auc_score

# ══ 标准流程：必须配早停 ═══════════════════
def train_lgbm(X_tr, y_tr, X_val, y_val, params=None):
    default = dict(
        n_estimators=5000,           # ★ 设很大，靠早停决定实际用多少
        learning_rate=0.05,
        num_leaves=31,               # ★ LightGBM 的主要复杂度参数
        max_depth=-1,                # -1 = 不限，靠 num_leaves 控制
        min_child_samples=20,
        subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8,
        reg_alpha=0.1, reg_lambda=0.1,
        random_state=42, n_jobs=-1, verbose=-1,
    )
    if params: default.update(params)

    model = lgb.LGBMClassifier(**default)
    model.fit(
        X_tr, y_tr,
        eval_set=[(X_val, y_val)],        # ★ 用验证集，不能用测试集
        eval_metric="auc",
        callbacks=[
            lgb.early_stopping(stopping_rounds=100, verbose=True),
            lgb.log_evaluation(period=200),
        ],
    )
    print(f"早停选定树数: {model.best_iteration_} / {default['n_estimators']}")
    return model

# ══ 演示不早停的过拟合 ═════════════════════
def demo_overfitting_without_early_stop(X_tr, y_tr, X_val, y_val):
    print("轮数   训练AUC   验证AUC   差距")
    for n in [50, 100, 300, 600, 1200, 2500]:
        m = lgb.LGBMClassifier(n_estimators=n, learning_rate=0.05,
                               random_state=42, verbose=-1, n_jobs=-1).fit(X_tr, y_tr)
        tr = roc_auc_score(y_tr, m.predict_proba(X_tr)[:, 1])
        va = roc_auc_score(y_val, m.predict_proba(X_val)[:, 1])
        flag = " ← 已过拟合" if tr - va > 0.08 else ""
        print(f"{n:5d}  {tr:.4f}  {va:.4f}  {tr-va:+.4f}{flag}")

# ══ 类别特征：LightGBM 原生处理 ════════════
def train_with_categorical(X_tr, y_tr, X_val, y_val, cat_cols):
    """高基数类别特征无需独热，直接标为 category 类型。"""
    for c in cat_cols:
        X_tr[c] = X_tr[c].astype("category")
        X_val[c] = X_val[c].astype("category")
    model = lgb.LGBMClassifier(n_estimators=3000, learning_rate=0.05,
                               random_state=42, verbose=-1, n_jobs=-1)
    model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], eval_metric="auc",
              categorical_feature=cat_cols,
              callbacks=[lgb.early_stopping(100, verbose=False)])
    return model

# ══ 缺失值：不要填充 ═══════════════════════
# ❌ X = X.fillna(X.median())          # 丢失了"缺失"这一信息
# ✅ 直接把含 NaN 的 X 传进去，模型会学习缺失值的最优分支方向

# ══ 类别不平衡 ═════════════════════════════
def make_imbalanced_params(y):
    n_pos, n_neg = int((y == 1).sum()), int((y == 0).sum())
    return {"scale_pos_weight": n_neg / n_pos}     # 或 class_weight="balanced"

# ══ K 折 + 早停：更可靠的评估与预测 ════════
def cv_train_predict(X, y, X_test, n_splits=5, params=None):
    """每折独立早停，测试集预测取各折平均——竞赛与生产的标准做法。"""
    oof = np.zeros(len(y))
    test_pred = np.zeros(len(X_test))
    skf = StratifiedKFold(n_splits, shuffle=True, random_state=42)

    for fold, (tr, va) in enumerate(skf.split(X, y), 1):
        Xtr = X.iloc[tr] if hasattr(X, "iloc") else X[tr]
        Xva = X.iloc[va] if hasattr(X, "iloc") else X[va]
        model = train_lgbm(Xtr, y[tr], Xva, y[va], params)
        oof[va] = model.predict_proba(Xva)[:, 1]
        test_pred += model.predict_proba(X_test)[:, 1] / n_splits
        print(f"  fold {fold} AUC = {roc_auc_score(y[va], oof[va]):.5f}")

    print(f"\nOOF AUC = {roc_auc_score(y, oof):.5f}")
    return oof, test_pred

# ══ SHAP 解释：GBDT 可解释性的标准方案 ═════
def explain_with_shap(model, X_sample):
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)
    shap.summary_plot(shap_values, X_sample)      # 全局重要性 + 方向
    # shap.force_plot(explainer.expected_value, shap_values[0], X_sample.iloc[0])  # 单样本
    return shap_values
```

## 复杂度

| 操作 | 时间 |
|---|---|
| 训练（精确分裂） | O(M · n · d · log n) |
| 训练（LightGBM 直方图） | **O(M · n_bins · d)**，与 n 弱相关 |
| 预测 | O(M · depth) |

**直方图算法是 LightGBM 快的核心**：把连续特征分成固定数量（默认 255）的桶，分裂时只需遍历桶而非全部样本值。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-ALGO-006 | 基学习器是决策树 |
| 前置 | KB-ALGO-007 | 与 Bagging 对照理解 |
| 前置 | KB-CORE-004 | "梯度"提升的梯度概念 |
| 相关 | KB-CORE-008 | GBDT 是最需要调参的常用模型 |
| 相关 | KB-CORE-007 | 类别编码与缺失值处理策略不同于其他模型 |

## 检索关键词

梯度提升, gradient boosting, GBDT, GBM, XGBoost, LightGBM, CatBoost, Boosting, 提升树, 残差, residual, 负梯度, 加法模型, additive model, 学习率, shrinkage, 早停, early stopping, num_leaves, max_depth, min_child_samples, subsample, colsample, scale_pos_weight, 按叶生长, leaf-wise, 按层生长, level-wise, 直方图算法, histogram, 二阶泰勒, 类别特征, categorical_feature, SHAP, 调参
