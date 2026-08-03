---
id: KB-ALGO-002
title: 逻辑回归
category: 经典算法
subcategory: 线性模型
tags: [监督学习, 分类, 线性模型, Sigmoid, 交叉熵, 概率输出, 可解释性]
difficulty: 入门
prerequisites: [KB-ALGO-001, KB-CORE-003]
related: [KB-ALGO-005, KB-CORE-006, KB-DL-001, KB-DL-003]
applicable_tasks: [二分类, 多分类]
data_types: [结构化表格, 文本]
api: sklearn.linear_model.LogisticRegression
updated: 2026-08-02
---

# 逻辑回归

## 一句话定义

逻辑回归在线性组合外套一个 Sigmoid 函数把输出压缩成概率，是分类任务最重要的基线模型——**名字有"回归"但它是分类算法**。

## 核心原理

### 从线性回归到分类

线性回归输出任意实数，但分类需要 `[0,1]` 的概率。解决方案是套一个 Sigmoid：

```
z = Xw + b                      线性部分
p = σ(z) = 1 / (1 + e^(-z))     压缩到 (0,1)
ŷ = 1 if p ≥ threshold else 0   阈值判决
```

### Sigmoid 的性质

| 输入 z | 输出 σ(z) | 含义 |
|---|---|---|
| −∞ | 0 | 极度确信为负类 |
| −2 | 0.12 | 倾向负类 |
| 0 | 0.5 | 完全不确定 |
| +2 | 0.88 | 倾向正类 |
| +∞ | 1 | 极度确信为正类 |

导数 `σ'(z) = σ(z)(1-σ(z))`，最大值仅 0.25（在 z=0 处）——这是 Sigmoid 导致梯度消失的原因（见 KB-DL-003）。

### 损失函数：交叉熵而非 MSE

```
L = -(1/n) Σ [ yᵢ log(pᵢ) + (1-yᵢ) log(1-pᵢ) ]
```

**为什么不用 MSE**（三个原因，见 KB-CORE-003 详述）：
1. Sigmoid + MSE 关于参数**非凸**，有多个局部极小
2. **梯度消失**：预测严重错误时 `σ'(z)≈0`，梯度趋零，学不动
3. 交叉熵由伯努利分布的最大似然推出，有概率解释

**交叉熵配 Sigmoid 的梯度极简洁**：

```
∂L/∂w = (1/n) Xᵀ(p - y)
```

`σ'` 被约掉，梯度直接正比于误差——错得越多，学得越快。

### 系数的可解释性：对数几率

```
log( p / (1-p) ) = Xw + b
```

左边是**对数几率（log-odds / logit）**。因此：

**权重 `wⱼ` 的含义：特征 j 每增加一个单位，事件发生的几率（odds）乘以 `exp(wⱼ)`。**

| `wⱼ` | `exp(wⱼ)` | 解释 |
|---|---|---|
| 0.69 | 2.0 | 几率翻倍 |
| 0 | 1.0 | 无影响 |
| −0.69 | 0.5 | 几率减半 |

这种"几率比"的解释在医学、金融风控领域被广泛使用，是逻辑回归难以被替代的原因。

### 多分类扩展

| 策略 | 机制 | sklearn 参数 |
|---|---|---|
| **Softmax（多项）** | 一个模型输出 K 个类别的概率，和为 1 | `multi_class="multinomial"`（默认） |
| **一对多 OvR** | 训练 K 个二分类器 | `multi_class="ovr"` |

Softmax 公式：`p_c = exp(z_c) / Σ_k exp(z_k)`

### 决策阈值：被严重低估的调节手段

默认 0.5 并不神圣。根据业务成本调整阈值往往比换更复杂的模型收益更大，且**成本几乎为零**。

| 场景 | 阈值方向 | 理由 |
|---|---|---|
| 医疗筛查 | 降低（如 0.3） | 提高召回，宁可误报不可漏诊 |
| 垃圾邮件 | 提高（如 0.7） | 提高精确率，误杀正常邮件代价高 |
| 金融风控 | 按成本矩阵计算 | FP 与 FN 有明确的货币成本 |

### 概率校准

逻辑回归的输出概率通常是**良好校准**的（预测 0.8 的样本中约 80% 确实是正类），这是它相对 SVM、树模型的一个优势。当下游需要用概率做期望值计算（如预期收益 = 概率 × 金额）时，校准性至关重要。

**注意**：加了强正则或类别权重后，校准性会下降，此时需用 `CalibratedClassifierCV` 重新校准。

## 数学表述

| 符号 | 含义 |
|---|---|
| `z = Xw + b` | logits（未激活的输出） |
| `σ(·)` | Sigmoid |
| `p` | 预测为正类的概率 |
| `C` | 正则强度的**倒数** |

**目标函数（带 L2 正则，sklearn 形式）**：

```
min_w   C · Σᵢ log(1 + exp(-ỹᵢ(xᵢᵀw + b)))  +  ½‖w‖²
```

其中 `ỹ ∈ {-1, +1}`。**注意 C 在损失项上**，因此 **C 越小正则越强**——与 `alpha` 方向相反，是高频混淆点。

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| `C` | 正则强度**倒数** | 过拟合 | 欠拟合 | 对数网格 1e-3 ~ 1e3 |
| `penalty` | 正则类型 | — | — | `l2`（默认）；需稀疏用 `l1` |
| `solver` | 优化算法 | — | — | `lbfgs`（默认）；`l1` 用 `liblinear`/`saga`；大数据用 `saga` |
| `class_weight` | 类别权重 | — | — | 不平衡时设 `"balanced"` |
| `max_iter` | 迭代上限 | 更可能收敛 | 可能未收敛报警告 | 1000 |
| `multi_class` | 多分类策略 | — | — | `multinomial` |
| 决策阈值 | 概率转类别 | 精确率↑召回率↓ | 召回率↑精确率↓ | 按业务成本定，非 0.5 |

## 适用条件

- **任何分类任务的第一个基线模型**
- 需要输出**校准良好的概率**
- 需要可解释性（对数几率比）
- 高维稀疏特征（如 TF-IDF 文本分类，效果常常出奇地好）
- 需要快速训练与毫秒级推理
- 样本量大而特征关系简单

## 不适用条件

- **特征与对数几率强非线性** → 需手动构造特征，或改用树模型/神经网络
- **存在复杂特征交互** → 线性模型需手动交叉
- **图像、音频等非结构化数据** → 用深度学习
- **特征间高度共线** → 系数不稳定，需加强 L2 正则
- **类别严重不平衡且未处理** → 需配合 `class_weight` 与阈值调整

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 以为是回归算法 | 名字误导 | 它是分类算法 |
| 不标准化就训练 | 正则对不同量纲不公平；收敛慢 | 用 Pipeline 加 StandardScaler |
| 混淆 `C` 与 `alpha` 方向 | `C = 1/alpha` | C 小 = 正则强 |
| 分类不用 `stratify` 划分 | 类别比例失衡，评估不稳 | `train_test_split(..., stratify=y)` |
| 不平衡数据只看准确率 | 全预测多数类也能高准确率 | 看 PR-AUC / Recall / F1 |
| 永远用 0.5 阈值 | 与业务成本无关 | 按成本或 F1 曲线优化阈值 |
| 直接比较未标准化的系数大小 | 系数受量纲影响 | 标准化后比较，或看 `exp(w)` |
| 用 MSE 作损失 | 非凸 + 梯度消失 | 用交叉熵（sklearn 默认已是） |

## 最小代码模板

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, LogisticRegressionCV
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import (classification_report, roc_auc_score,
                             average_precision_score, precision_recall_curve,
                             confusion_matrix)

# ══ 基线模型 ═══════════════════════════════
X_tr, X_te, y_tr, y_te = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)      # ★ 分类必加 stratify

clf = make_pipeline(
    StandardScaler(),                                       # ★ 必须标准化
    LogisticRegression(C=1.0, max_iter=1000, class_weight=None, random_state=42),
)
clf.fit(X_tr, y_tr)

proba = clf.predict_proba(X_te)[:, 1]
print(classification_report(y_te, clf.predict(X_te), digits=4))
print(f"ROC-AUC {roc_auc_score(y_te, proba):.4f} | "
      f"PR-AUC {average_precision_score(y_te, proba):.4f}")

# ══ 系数解读：对数几率比 ═══════════════════
coefs = clf[-1].coef_[0]
report = pd.DataFrame({
    "特征": feature_names,
    "系数(log-odds)": coefs,
    "几率比 exp(w)": np.exp(coefs),
}).sort_values("系数(log-odds)", key=abs, ascending=False)
print("\n影响最大的 10 个特征:")
print(report.head(10).to_string(index=False))
# 几率比 2.0 → 该特征每增加 1 个标准差，事件几率翻倍

# ══ 阈值优化：零成本的效果提升 ═════════════
def optimize_threshold(y_true, y_proba, mode="f1", cost_fp=1.0, cost_fn=5.0):
    prec, rec, thr = precision_recall_curve(y_true, y_proba)
    if mode == "f1":
        f1 = 2 * prec * rec / (prec + rec + 1e-12)
        best = thr[int(np.argmax(f1[:-1]))]
        print(f"F1 最优阈值 = {best:.3f}（F1 = {f1.max():.4f}）")
    else:                                   # 按业务成本
        best, best_cost = 0.5, float("inf")
        for t in np.linspace(0.01, 0.99, 99):
            tn, fp, fn, tp = confusion_matrix(
                y_true, (y_proba >= t).astype(int), labels=[0, 1]).ravel()
            cost = fp * cost_fp + fn * cost_fn
            if cost < best_cost:
                best, best_cost = t, cost
        print(f"成本最优阈值 = {best:.3f}（总成本 {best_cost:.1f}）")
    return best

best_t = optimize_threshold(y_te, proba, mode="f1")
print("\n调整阈值后:")
print(classification_report(y_te, (proba >= best_t).astype(int), digits=4))

# ══ 类别不平衡处理 ═════════════════════════
clf_balanced = make_pipeline(
    StandardScaler(),
    LogisticRegression(class_weight="balanced", max_iter=1000, random_state=42),
)
# 注意：加了 class_weight 后概率校准性下降，
# 若下游需要准确概率，用 CalibratedClassifierCV 重新校准

# ══ 概率校准检查 ═══════════════════════════
def check_calibration(y_true, y_proba, n_bins=10):
    """检查预测概率是否可信：预测 0.8 的样本中是否约 80% 为正类。"""
    from sklearn.calibration import calibration_curve
    frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins)
    err = np.abs(frac_pos - mean_pred).mean()
    print(f"\n平均校准误差 = {err:.4f}" +
          ("（校准良好）" if err < 0.05 else "（校准较差，考虑 CalibratedClassifierCV）"))
    for mp, fp_ in zip(mean_pred, frac_pos):
        print(f"  预测概率 ~{mp:.2f} → 实际正类比例 {fp_:.2f}")
    return frac_pos, mean_pred

check_calibration(y_te, proba)

# ══ 自动选 C ═══════════════════════════════
cv_clf = make_pipeline(
    StandardScaler(),
    LogisticRegressionCV(Cs=np.logspace(-3, 3, 20), cv=5,
                         scoring="roc_auc", max_iter=1000, n_jobs=-1),
)
cv_clf.fit(X_tr, y_tr)
print(f"\n最优 C = {cv_clf[-1].C_[0]:.4f}")

# ══ L1 正则做特征选择 ══════════════════════
sparse_clf = make_pipeline(
    StandardScaler(),
    LogisticRegression(penalty="l1", solver="liblinear", C=0.1, max_iter=1000),
)
sparse_clf.fit(X_tr, y_tr)
n_kept = int(np.sum(np.abs(sparse_clf[-1].coef_[0]) > 1e-6))
print(f"L1 正则保留 {n_kept}/{X.shape[1]} 个特征")
```

## 复杂度

| 操作 | 时间 |
|---|---|
| 训练（lbfgs） | O(nd) 每轮迭代 |
| 预测 | O(d) |

推理极快，适合高并发在线服务。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-ALGO-001 | 逻辑回归 = 线性回归 + Sigmoid |
| 前置 | KB-CORE-003 | 使用交叉熵损失 |
| 推广 | KB-DL-001 | 单个神经元就是逻辑回归 |
| 对比 | KB-ALGO-005 | SVM 最大化间隔，不输出校准概率 |
| 对比 | KB-ALGO-004 | 朴素贝叶斯是生成式，逻辑回归是判别式 |
| 相关 | KB-CORE-006 | 阈值优化与指标选择 |
| 相关 | KB-DL-003 | Sigmoid 的梯度消失问题 |

## 检索关键词

逻辑回归, logistic regression, Sigmoid, 对数几率, log odds, logit, 几率比, odds ratio, 交叉熵, cross entropy, 对数损失, log loss, 二分类, binary classification, Softmax, 多分类, 决策阈值, decision threshold, 概率校准, calibration, class_weight, C参数, 判别式模型, discriminative, 可解释性, interpretability, 基线模型
