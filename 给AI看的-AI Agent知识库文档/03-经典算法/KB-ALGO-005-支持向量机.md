---
id: KB-ALGO-005
title: 支持向量机 SVM
category: 经典算法
subcategory: 核方法
tags: [监督学习, 分类, 回归, 核方法, 最大间隔, 铰链损失, 支持向量]
difficulty: 进阶
prerequisites: [KB-ALGO-002, KB-MATH-004]
related: [KB-ALGO-008, KB-CORE-005, KB-CORE-007]
applicable_tasks: [二分类, 多分类, 回归, 异常检测]
data_types: [结构化表格, 文本]
api: sklearn.svm.SVC
updated: 2026-08-02
---

# 支持向量机 SVM

## 一句话定义

SVM 寻找一个使两类样本间隔最大的分界面，并通过核技巧在不显式升维的情况下处理非线性可分问题。

## 核心原理

### 最大间隔

多条直线都能分开两类数据，SVM 选**离最近样本最远**的那条：

```
    ○  ○           间隔边界
  ○   ○  ┊ ─ ─ ─ ─ ─ ─ ─
    ○  ○ ┊
 ─────────●─────────────  ← 决策边界（最大间隔超平面）
        ┊ ●
 ─ ─ ─ ─┊  ●  ●
        ┊    ●  ●
   ┊ 上的样本 = 支持向量
```

**支持向量**：恰好位于间隔边界上（或违反间隔）的样本。**只有它们决定决策边界**——删除其余所有样本，模型完全不变。这是 SVM 的核心特性，也是它在小样本上稳健的原因。

### 软间隔与 C

现实数据往往线性不可分。软间隔允许部分样本越界，用松弛变量 `ξᵢ` 度量违反程度，`C` 控制惩罚强度：

| C | 对错分的容忍 | 间隔 | 支持向量数 | 风险 |
|---|---|---|---|---|
| 大（如 100） | 低，尽量分对每个点 | 窄 | 少 | **过拟合** |
| 小（如 0.01） | 高，允许更多错分 | 宽 | 多 | **欠拟合** |

### 核技巧

线性不可分时，把数据映射到更高维空间：

```
原空间（1维，不可分）:     ●●●○○○●●●
映射 φ(x) = (x, x²) 后:    在二维空间中可用直线分开
```

**核技巧的精髓**：SVM 的对偶形式中只出现样本间的内积 `xᵢᵀxⱼ`。因此只需定义一个核函数 `K(xᵢ,xⱼ) = φ(xᵢ)ᵀφ(xⱼ)`，**无需显式计算 φ**——即使 φ 映射到无穷维空间。

| 核 | 公式 | 适用 |
|---|---|---|
| **线性** | `xᵀz` | 特征维度高（文本）；样本量大；线性可分 |
| **RBF（高斯）** | `exp(-γ‖x-z‖²)` | **默认首选**；处理非线性 |
| 多项式 | `(γxᵀz + r)^d` | 特定结构 |
| Sigmoid | `tanh(γxᵀz + r)` | 少用 |

### gamma 参数（RBF 核）

`γ` 控制单个样本的影响范围：

| γ | 影响半径 | 决策边界 | 风险 |
|---|---|---|---|
| 大 | 小 | 高度弯曲，围绕每个点 | **过拟合** |
| 小 | 大 | 平滑，接近线性 | **欠拟合** |

`gamma="scale"`（sklearn 默认）自动设为 `1/(d·Var(X))`，通常是好起点。

**C 与 gamma 需要联合调优**，二者共同决定复杂度。标准做法是在对数网格上做二维网格搜索。

### 铰链损失

```
L = max(0, 1 - y·f(x))
```

与逻辑回归的对数损失对比：

| | 铰链损失（SVM） | 对数损失（逻辑回归） |
|---|---|---|
| 分对且间隔足够的样本 | **损失恰为 0**，不参与更新 | 仍有小损失 |
| 输出 | 到边界的距离（无概率含义） | 校准良好的概率 |
| 对异常值 | 较稳健 | 较敏感 |
| 稀疏性 | 只有支持向量起作用 | 全部样本参与 |

### 变体

| 变体 | 用途 |
|---|---|
| `SVC` | 分类（核 SVM） |
| `LinearSVC` | 线性核的高效实现，**大数据首选** |
| `SVR` / `LinearSVR` | 回归（ε-不敏感损失） |
| `OneClassSVM` | 异常检测 |
| `SGDClassifier(loss="hinge")` | 用 SGD 训练线性 SVM，可处理百万级样本 |

## 数学表述

**原始问题（软间隔）**：

```
min_{w,b,ξ}  ½‖w‖² + C Σᵢ ξᵢ
s.t.         yᵢ(wᵀxᵢ + b) ≥ 1 - ξᵢ,  ξᵢ ≥ 0
```

`½‖w‖²` 最小化等价于间隔 `2/‖w‖` 最大化。

**对偶问题**（核技巧由此而来）：

```
max_α   Σᵢ αᵢ - ½ ΣᵢΣⱼ αᵢαⱼ yᵢyⱼ K(xᵢ, xⱼ)
s.t.    0 ≤ αᵢ ≤ C,   Σᵢ αᵢyᵢ = 0
```

`αᵢ > 0` 的样本即支持向量。**目标函数只依赖 `K(xᵢ,xⱼ)`，不依赖 φ 本身**。

**决策函数**：

```
f(x) = Σ_{i ∈ SV} αᵢ yᵢ K(xᵢ, x) + b
```

推理成本正比于支持向量数量——支持向量多时推理会变慢。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `C` | 错分惩罚 | 边界复杂，过拟合 | 边界平滑，欠拟合 | 对数网格 1e-3 ~ 1e3 |
| `gamma` | RBF 影响半径倒数 | 边界弯曲，过拟合 | 边界平滑，欠拟合 | `"scale"` 起步；网格 1e-4 ~ 1e1 |
| `kernel` | 核函数 | — | — | `rbf` 默认；高维文本用 `linear` |
| `class_weight` | 类别权重 | — | — | 不平衡时 `"balanced"` |
| `probability` | 是否输出概率 | 训练慢 5–10 倍 | — | 通常 False；需要概率时才开 |
| `cache_size` | 核矩阵缓存 (MB) | 训练更快 | — | 500–2000 |
| `epsilon` | SVR 的不敏感带宽 | 更稀疏、欠拟合 | 更贴合数据 | 0.1 |

## 适用条件

- **中小规模数据**（样本量 < 5 万）
- 特征维度高甚至高于样本数（文本分类用线性核）
- 需要清晰的决策边界且类别间有较好的分隔
- 数据中有少量异常值（软间隔有一定容忍）
- 二分类任务（多分类需 OvO/OvR，成本上升）

## 不适用条件

- **大规模数据**（> 10 万样本）→ 训练复杂度约 O(n²)~O(n³)，不可接受。改用 `LinearSVC`、`SGDClassifier` 或 LightGBM
- **需要校准的概率输出** → SVM 无原生概率；`probability=True` 用 Platt 缩放，训练慢且校准一般
- **特征未标准化** → 核函数基于距离，必须缩放
- **需要特征重要性解释** → 非线性核下无法直接解释
- **类别严重重叠** → 最大间隔思想失去优势，树模型或逻辑回归更合适
- **有大量缺失值** → SVM 不原生处理，需先填充

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 不标准化就训练 | 核函数基于距离，大量纲特征主导 | **必须 StandardScaler** |
| 大数据上用 `SVC(kernel="rbf")` | O(n²)~O(n³)，几小时甚至跑不完 | 用 `LinearSVC` 或换 LightGBM |
| 只调 C 不调 gamma | 二者联合决定复杂度 | 二维对数网格搜索 |
| 默认开 `probability=True` | 训练慢 5–10 倍 | 不需要概率就关闭 |
| 认为 SVM 输出的是概率 | `decision_function` 是到边界的距离 | 需要概率时用 `CalibratedClassifierCV` |
| 高维文本用 RBF 核 | 高维下 RBF 常不如线性核，且慢得多 | 文本用 `LinearSVC` |
| 类别不平衡不做处理 | 决策边界偏向多数类 | `class_weight="balanced"` |

## 最小代码模板

```python
import numpy as np
from sklearn.svm import SVC, LinearSVC, SVR, OneClassSVM
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.calibration import CalibratedClassifierCV

# ══ 标准用法：必须标准化 ═══════════════════
svm = make_pipeline(
    StandardScaler(),                                   # ★ 必须
    SVC(kernel="rbf", C=1.0, gamma="scale",
        class_weight=None, random_state=42),
)
# svm.fit(X_tr, y_tr); print(svm.score(X_te, y_te))

# ══ C 与 gamma 的二维网格搜索 ══════════════
def tune_svm(X, y, cv=5, scoring="f1_macro"):
    grid = GridSearchCV(
        make_pipeline(StandardScaler(), SVC(random_state=42)),
        {"svc__C": np.logspace(-2, 3, 6),            # ★ 对数网格
         "svc__gamma": np.logspace(-4, 1, 6),
         "svc__kernel": ["rbf"]},
        cv=cv, scoring=scoring, n_jobs=-1, verbose=1)
    grid.fit(X, y)
    print(f"最优参数 {grid.best_params_}  {scoring}={grid.best_score_:.4f}")

    # 可视化 C-gamma 热力图，判断是否搜到边界
    import pandas as pd
    res = pd.DataFrame(grid.cv_results_)
    pivot = res.pivot_table(index="param_svc__gamma",
                            columns="param_svc__C",
                            values="mean_test_score")
    print("\nC-gamma 网格分数:\n", pivot.round(4))
    print("若最优值落在网格边缘，需扩大搜索范围")
    return grid

# ══ 大数据：改用 LinearSVC ═════════════════
def choose_svm_variant(n_samples, n_features, is_text=False):
    if n_samples > 100_000:
        return "SGDClassifier(loss='hinge')  # 或直接换 LightGBM"
    if n_samples > 20_000 or is_text or n_features > n_samples:
        return "LinearSVC(dual='auto')  # 线性核高效实现"
    return "SVC(kernel='rbf')  # 可承受 O(n²)"

for n, d, txt in [(1000, 20, False), (50_000, 30, False), (5000, 50_000, True)]:
    print(f"n={n:>7} d={d:>6} 文本={txt} → {choose_svm_variant(n, d, txt)}")

# ══ 支持向量分析 ═══════════════════════════
def analyze_support_vectors(fitted_pipeline, n_train):
    svc = fitted_pipeline[-1]
    n_sv = svc.support_.shape[0]
    ratio = n_sv / n_train
    print(f"支持向量 {n_sv}/{n_train} = {ratio:.1%}")
    if ratio > 0.5:
        print("⚠ 支持向量比例过高：模型可能过拟合，或 C 太大 / gamma 太大")
        print("  同时意味着推理成本高（推理复杂度正比于支持向量数）")
    elif ratio < 0.05:
        print("支持向量很少：模型简洁，推理快")
    return n_sv

# ══ 需要概率时：外部校准 ═══════════════════
def svm_with_probability(X_tr, y_tr):
    """比 SVC(probability=True) 更可控的做法。"""
    base = make_pipeline(StandardScaler(), SVC(kernel="rbf", C=1.0))
    calibrated = CalibratedClassifierCV(base, method="sigmoid", cv=5)
    calibrated.fit(X_tr, y_tr)
    return calibrated

# ══ SVR：回归任务 ══════════════════════════
svr = make_pipeline(StandardScaler(),
                    SVR(kernel="rbf", C=1.0, epsilon=0.1, gamma="scale"))
# epsilon 定义不敏感带：误差在 ±epsilon 内不计损失，产生稀疏解

# ══ OneClassSVM：无监督异常检测 ════════════
def detect_anomalies(X, nu=0.05):
    """nu 是异常样本比例的上界。"""
    det = make_pipeline(StandardScaler(),
                        OneClassSVM(kernel="rbf", gamma="scale", nu=nu))
    pred = det.fit_predict(X)          # -1 = 异常, 1 = 正常
    print(f"检出异常 {(pred == -1).sum()}/{len(X)} ({(pred == -1).mean():.1%})")
    return pred
```

## 复杂度

| 操作 | 时间 | 空间 |
|---|---|---|
| 训练（核 SVM） | **O(n²d) ~ O(n³d)** | O(n²)（核矩阵） |
| 训练（LinearSVC） | O(nd) | O(nd) |
| 预测（核 SVM） | O(n_sv · d) | O(n_sv · d) |

**训练复杂度是 SVM 最大的工程约束**——这是它在大数据时代逐渐被 GBDT 取代的主因。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-ALGO-002 | 同为线性分类器，损失函数不同 |
| 前置 | KB-MATH-004 | 对偶问题与拉格朗日乘子 |
| 对比 | KB-ALGO-008 | 大数据表格任务上 GBDT 通常更优 |
| 相关 | KB-CORE-005 | `½‖w‖²` 即 L2 正则 |
| 相关 | KB-CORE-007 | 必须标准化 |

## 检索关键词

支持向量机, SVM, support vector machine, 最大间隔, maximum margin, 支持向量, support vector, 软间隔, soft margin, 松弛变量, slack variable, 核技巧, kernel trick, 核函数, kernel function, RBF核, 高斯核, gaussian kernel, 线性核, 多项式核, gamma, C参数, 铰链损失, hinge loss, 对偶问题, dual problem, LinearSVC, SVR, OneClassSVM, 异常检测
