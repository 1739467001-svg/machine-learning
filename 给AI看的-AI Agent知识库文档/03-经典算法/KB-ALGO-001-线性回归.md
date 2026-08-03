---
id: KB-ALGO-001
title: 线性回归
category: 经典算法
subcategory: 线性模型
tags: [监督学习, 回归, 线性模型, 最小二乘, 正则化, Ridge, Lasso]
difficulty: 入门
prerequisites: [KB-MATH-001, KB-CORE-001]
related: [KB-ALGO-002, KB-CORE-003, KB-CORE-004, KB-CORE-005]
applicable_tasks: [回归]
data_types: [结构化表格]
api: sklearn.linear_model.LinearRegression
updated: 2026-08-02
---

# 线性回归

## 一句话定义

线性回归用特征的加权和预测连续数值，是最简单、最可解释、最应该作为回归任务基线的模型。

## 核心原理

### 模型形式

```
ŷ = w₁x₁ + w₂x₂ + ... + wₙxₙ + b = Xw + b
```

每个权重 `wⱼ` 的含义：**在其他特征不变的前提下，特征 j 每增加一个单位，预测值平均变化 wⱼ**。这种直接可读的解释性是线性回归最大的价值。

### 两种求解方式

**① 解析解（正规方程）** —— 直接求最优

```
w = (XᵀX)⁻¹ Xᵀ y
```

| 优点 | 缺点 |
|---|---|
| 一步到位，无需调学习率 | O(n³) 复杂度，特征数 > 几千时不可行 |
| 精确最优 | `XᵀX` 在特征高度相关时接近奇异，数值不稳定 |

**② 梯度下降** —— 迭代逼近

```
∂MSE/∂w = -(2/n) Xᵀ(y - ŷ)
w ← w - η · ∂MSE/∂w
```

特征数多、样本量大时的标准做法。**必须先标准化**，否则不同量纲的特征会导致损失等高线极扁、收敛困难（见 KB-CORE-004）。

### 三个正则化变体

| 模型 | 惩罚项 | 特点 | 何时用 |
|---|---|---|---|
| **LinearRegression** | 无 | 无偏但方差大 | 特征少且不相关 |
| **Ridge（L2）** | `α‖w‖²` | 权重收缩不为零；处理共线性 | **默认选择** |
| **Lasso（L1）** | `α‖w‖₁` | 部分权重压到 0，自带特征选择 | 特征多且怀疑大量无用 |
| **ElasticNet** | 两者组合 | 兼顾稀疏与稳定 | 特征相关且需稀疏 |

### 多重共线性问题

当特征之间高度相关时：

| 现象 | 后果 |
|---|---|
| `XᵀX` 接近奇异 | 解不稳定，数据微小变化导致权重剧变 |
| 权重方差极大 | 系数符号可能与常识相反 |
| **但预测精度不一定下降** | 只影响可解释性，不一定影响预测 |

**诊断**：方差膨胀因子 VIF > 10 提示严重共线性。
**处理**：用 Ridge（L2 天然缓解）；或删除冗余特征；或用 PCA 降维。

### 线性回归的五个前提假设

| 假设 | 违反后果 | 检查方法 |
|---|---|---|
| 线性关系 | 系统性欠拟合 | 残差 vs 预测值散点图应无模式 |
| 残差独立 | 标准误低估 | Durbin-Watson 检验；时序数据常违反 |
| 同方差性 | 标准误不准 | 残差图的散布应均匀，不呈喇叭形 |
| 残差正态 | 影响置信区间 | Q-Q 图 |
| 无多重共线性 | 系数不稳定 | VIF |

**重要区分**：这些假设主要影响**统计推断**（系数的显著性检验、置信区间）。若只关心**预测精度**，违反正态性和同方差性的影响有限。

### 处理非线性

线性回归的"线性"指对**参数**线性，不是对特征线性。可以：
- 加多项式特征：`x, x², x³`
- 加交互项：`x₁x₂`
- 对特征或标签做变换：`log(x)`、`√x`
- **标签长尾时对标签做 `log1p` 变换**（回归任务的高频有效技巧）

## 数学表述

| 符号 | 含义 |
|---|---|
| `X ∈ ℝ^{n×d}` | 特征矩阵 |
| `w ∈ ℝ^d` | 权重向量 |
| `b` | 截距 |
| `α` | 正则强度 |

**目标函数**：

```
普通最小二乘： min ‖y - Xw - b‖²
Ridge：        min ‖y - Xw - b‖² + α‖w‖₂²
Lasso：        min (1/2n)‖y - Xw - b‖² + α‖w‖₁
```

**Ridge 解析解**：

```
w = (XᵀX + αI)⁻¹ Xᵀ y
```

`αI` 保证矩阵可逆——这是 L2 正则在数值上的直接价值。Lasso 因 L1 不可导无解析解，用坐标下降或 LARS 求解。

## 关键参数

| 参数 | 模型 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|---|
| `alpha` | Ridge/Lasso | 正则强度 | 欠拟合，权重趋 0 | 过拟合 | 对数网格 1e-4 ~ 1e2 |
| `l1_ratio` | ElasticNet | L1 占比 | 更稀疏 | 更接近 Ridge | 0.1 ~ 0.9 |
| `fit_intercept` | 全部 | 是否学截距 | — | — | True（数据未中心化时必须） |
| `max_iter` | Lasso/ElasticNet | 迭代上限 | 更精确但慢 | 可能未收敛 | 1000+ |
| `solver` | Ridge | 求解器 | — | — | `auto`；大数据用 `saga` |

## 适用条件

- **任何回归任务的第一个基线模型**
- 需要可解释性（能直接读出每个特征的影响方向与大小）
- 特征与标签近似线性关系
- 样本量少于特征数时（配合强正则）
- 需要外推到训练数据范围之外（树模型无法外推）

## 不适用条件

- **特征与标签关系强非线性且未做变换** → 用树模型或神经网络
- **存在复杂特征交互** → 线性模型需手动构造交互项，树模型自动学习
- **特征中有大量无序类别** → 独热后维度爆炸，树模型更合适
- **数据中有严重异常值** → MSE 被平方放大，改用 Huber 损失或 RANSAC
- **需要预测概率的分类任务** → 用逻辑回归（见 KB-ALGO-002）

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 用梯度下降前不标准化 | 损失等高线极扁，震荡或不收敛 | 先 StandardScaler |
| 正则化前不标准化 | 惩罚项对不同量纲特征不公平 | **正则化必须配合标准化** |
| 认为大权重 = 重要特征 | 权重大小依赖特征量纲 | 标准化后再比较；或用排列重要性 |
| 把相关性当因果 | 系数只反映统计关联 | 因果推断需要专门方法 |
| R² 高就是好模型 | 增加任何特征都会使 R² 上升 | 看调整后 R² 或交叉验证 |
| 用 LinearRegression 处理共线性数据 | 系数极不稳定 | 用 Ridge |
| 长尾标签直接回归 | 大值样本主导梯度 | 对标签 `log1p`，评估时 `expm1` 还原 |

## 最小代码模板

```python
import numpy as np
from sklearn.linear_model import LinearRegression, Ridge, Lasso, RidgeCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score

# ══ 基线模型：任何回归任务的第一步 ═════════
X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=42)

# ★ 正则化必须配合标准化，用 Pipeline 防泄漏
pipe = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
pipe.fit(X_tr, y_tr)
pred = pipe.predict(X_te)
print(f"RMSE {root_mean_squared_error(y_te, pred):.4f} | "
      f"MAE {mean_absolute_error(y_te, pred):.4f} | R² {r2_score(y_te, pred):.4f}")

# ══ 自动选 alpha ═══════════════════════════
ridge_cv = make_pipeline(StandardScaler(),
                         RidgeCV(alphas=np.logspace(-4, 3, 30), cv=5))
ridge_cv.fit(X_tr, y_tr)
print(f"最优 alpha = {ridge_cv[-1].alpha_:.4f}")

# ══ 系数解读（标准化后才可横向比较）════════
import pandas as pd
coef = pd.Series(ridge_cv[-1].coef_, index=feature_names).sort_values(key=abs, ascending=False)
print("\n影响最大的 10 个特征（标准化尺度）:")
print(coef.head(10))
# 正号 = 该特征增大时预测值上升；负号相反

# ══ 长尾标签：对数变换往往大幅提升 ═════════
def fit_with_log_target(model, X_tr, y_tr, X_te, y_te):
    """标签长尾时的标准做法：log1p 训练，expm1 还原后评估。"""
    model.fit(X_tr, np.log1p(y_tr))
    pred = np.expm1(model.predict(X_te))          # ★ 必须还原回原空间
    return {"RMSE": root_mean_squared_error(y_te, pred),
            "MAE": mean_absolute_error(y_te, pred)}

# ══ 共线性诊断：VIF ════════════════════════
def compute_vif(X_df):
    from statsmodels.stats.outliers_influence import variance_inflation_factor
    Xs = StandardScaler().fit_transform(X_df)
    vif = pd.DataFrame({
        "特征": X_df.columns,
        "VIF": [variance_inflation_factor(Xs, i) for i in range(Xs.shape[1])],
    }).sort_values("VIF", ascending=False)
    high = vif[vif["VIF"] > 10]
    if len(high):
        print(f"⚠ {len(high)} 个特征 VIF > 10，存在严重共线性，建议用 Ridge 或删除冗余:")
        print(high.to_string(index=False))
    return vif

# ══ 处理非线性：多项式特征 ═════════════════
poly_pipe = make_pipeline(
    PolynomialFeatures(degree=2, include_bias=False),
    StandardScaler(),
    Ridge(alpha=10.0),        # 多项式特征多，需要更强正则
)
print(f"\n多项式 Ridge CV R² = {cross_val_score(poly_pipe, X, y, cv=5, scoring='r2').mean():.4f}")

# ══ 残差诊断：检验线性假设 ═════════════════
def residual_diagnosis(y_true, y_pred):
    import matplotlib.pyplot as plt
    resid = y_true - y_pred
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].scatter(y_pred, resid, alpha=.4, s=12)
    ax[0].axhline(0, color="r", ls="--")
    ax[0].set_xlabel("预测值"); ax[0].set_ylabel("残差")
    ax[0].set_title("残差图（应无明显模式）")
    from scipy import stats
    stats.probplot(resid, dist="norm", plot=ax[1])
    ax[1].set_title("Q-Q 图（应接近直线）")
    plt.tight_layout()
    # 自动判断
    if np.corrcoef(np.abs(resid), y_pred)[0, 1] > 0.3:
        print("⚠ 残差呈喇叭形（异方差）：考虑对标签做对数变换")
```

## 复杂度

| 操作 | 时间 | 空间 |
|---|---|---|
| 解析解训练 | O(nd² + d³) | O(d²) |
| 梯度下降训练 | O(nd) 每轮 | O(d) |
| 预测 | O(d) | O(d) |

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-001 | 预测与解析解都是矩阵运算 |
| 推广 | KB-ALGO-002 | 逻辑回归 = 线性回归 + Sigmoid |
| 相关 | KB-CORE-003 | 使用 MSE 损失 |
| 相关 | KB-CORE-004 | 梯度下降求解 |
| 相关 | KB-CORE-005 | Ridge/Lasso 是正则化的直接应用 |
| 对比 | KB-ALGO-006 | 决策树无需线性假设但无法外推 |

## 检索关键词

线性回归, linear regression, 最小二乘, OLS, least squares, 正规方程, normal equation, 岭回归, Ridge, L2, Lasso, L1, 弹性网络, ElasticNet, 多重共线性, multicollinearity, VIF, 方差膨胀因子, 残差, residual, 同方差, homoscedasticity, 异方差, heteroscedasticity, Q-Q图, 多项式回归, polynomial regression, 系数解释, coefficient, 基线模型, baseline, 外推, extrapolation
