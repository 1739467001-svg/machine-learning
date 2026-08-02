---
id: KB-CORE-006
title: 模型评估与验证
category: 核心概念
subcategory: 评估方法
tags: [模型评估, 混淆矩阵, 准确率, 精确率, 召回率, F1, ROC-AUC, 交叉验证, 数据泄漏]
difficulty: 入门
prerequisites: [KB-CORE-001]
related: [KB-CORE-002, KB-CORE-007, KB-CORE-008, KB-NLP-007]
applicable_tasks: [二分类, 多分类, 多标签分类, 回归]
data_types: [结构化表格, 图像, 文本, 时间序列]
api: sklearn.metrics
updated: 2026-08-02
---

# 模型评估与验证

## 一句话定义

模型评估用可靠的数据划分与恰当的指标，估计模型在真实场景中的表现——用错指标或划分方式，会让整个项目基于错误的结论前进。

## 核心原理

### 数据划分的三条铁律

```
全部数据
  ├── 训练集 60%  → 学习模型参数
  ├── 验证集 20%  → 选超参数、比较模型（可反复使用）
  └── 测试集 20%  → 最终评估（只用一次）
```

**铁律一：测试集只能用一次。** 一旦用它调过参数，它就变成了验证集，你就不再拥有无偏的泛化估计。

**铁律二：任何统计量只能从训练集计算。** 标准化的均值方差、填充用的中位数、目标编码的类别均值——全部只能用训练集算，然后应用到验证/测试集。口诀：**训练集 `fit_transform`，其他集只 `transform`**。

**铁律三：时序数据必须按时间切分。** 用未来数据训练、过去数据测试是最典型的泄漏。

### 数据泄漏：评估失效的首要原因

| 泄漏类型 | 表现 | 排查方法 |
|---|---|---|
| **预处理泄漏** | 在全部数据上 fit scaler / encoder | 全部预处理放进 Pipeline |
| **特征泄漏** | 特征包含标签信息或未来信息 | 逐个问"预测时刻能否拿到这个值" |
| **时间泄漏** | 时序数据随机划分 | 用 `TimeSeriesSplit` |
| **分组泄漏** | 同一用户样本同时在训练和测试集 | 用 `GroupKFold` |
| **重复样本泄漏** | 重复数据被分到不同集合 | 划分前去重 |
| **过采样泄漏** | 先 SMOTE 再划分 | SMOTE 放进 `imblearn.Pipeline` |

**典型泄漏特征举例**：

| 任务 | 泄漏特征 | 为什么 |
|---|---|---|
| 用户流失预测 | 账户注销日期、最后活跃距今天数 | 流失后才产生 |
| 贷款违约预测 | 催收次数、逾期天数 | 违约后才产生 |
| 疾病诊断 | 治疗方案、住院天数 | 确诊后才产生 |

**共同特征：这些字段在标签确定之后才存在，线上预测时拿不到。**

### 混淆矩阵：所有分类指标的源头

```
                    预测
              负例(0)    正例(1)
         ┌──────────┬──────────┐
  真 负例│    TN    │    FP    │ ← 误报（虚惊一场）
  实 (0) │  真阴性   │  假阳性   │
  情     ├──────────┼──────────┤
  况 正例│    FN    │    TP    │
     (1) │  假阴性   │  真阳性   │
         └──────────┴──────────┘
              ↑
         漏报（放跑了）
```

### 四个核心分类指标

| 指标 | 公式 | 问的问题 | 何时关注 |
|---|---|---|---|
| **准确率** | `(TP+TN)/全部` | 总体对了多少 | **仅类别平衡时有意义** |
| **精确率** | `TP/(TP+FP)` | 报警的里面有多少是真的 | 误报代价高（垃圾邮件过滤） |
| **召回率** | `TP/(TP+FN)` | 真的里面找出了多少 | 漏报代价高（癌症筛查） |
| **F1** | `2PR/(P+R)` | 精确率与召回率的调和平均 | 两者都重要 |

### 准确率陷阱

```
1000 笔交易，10 笔欺诈（1%）
一个"全部预测为正常"的模型：
  准确率 = 99.0%   ← 看起来很好
  召回率 = 0.0%    ← 一笔欺诈都没抓到
```

**在不平衡数据上，准确率是最具欺骗性的指标。** 其数学根源见 KB-MATH-002 的基础率谬误。

### ROC-AUC 与 PR-AUC

| | ROC-AUC | PR-AUC (AP) |
|---|---|---|
| 横纵轴 | FPR vs TPR | Recall vs Precision |
| 含义 | 随机取一正一负，正样本得分更高的概率 | 精确率-召回率曲线下面积 |
| 对不平衡 | **不敏感**（可能虚高） | **敏感，更能反映实际效果** |
| 基准值 | 0.5（随机） | 正样本比例 |
| 何时用 | 类别较平衡；关心整体排序 | **正样本稀少时首选** |

**AUC 的关键性质**：与决策阈值无关，衡量的是模型的**排序能力**。AUC 高但业务效果差，通常是阈值没调好或正样本太稀少。

### 回归指标

| 指标 | 特点 | 何时用 |
|---|---|---|
| **MAE** | 单位与标签一致；对异常值稳健 | 有异常值 |
| **MSE** | 重罚大误差；单位是标签平方 | 大误差不可接受 |
| **RMSE** | MSE 开方，单位一致 | **通用首选** |
| **R²** | 无量纲，可跨数据集比较 | 汇报解释力 |
| **MAPE** | 百分比，业务易懂 | 标签不含 0 且量级差异大 |

**R² 可以为负**：当模型比"永远预测均值"还差时。看到负 R² 说明模型有严重问题。

### 交叉验证的选择

| 划分器 | 适用场景 | 关键点 |
|---|---|---|
| `KFold` | 常规回归 | 记得 `shuffle=True` |
| **`StratifiedKFold`** | **分类（默认用它）** | 保持各折类别比例 |
| **`TimeSeriesSplit`** | **时序数据** | 训练集始终在验证集之前 |
| **`GroupKFold`** | 有分组结构（同用户多条记录） | 同组不跨折 |
| `StratifiedGroupKFold` | 分组 + 不平衡 | 兼顾两者 |
| `RepeatedStratifiedKFold` | 小数据集 | 多次重复降低划分随机性 |

**必须同时看均值和标准差**：`0.85 ± 0.02` 比 `0.87 ± 0.15` 更值得信赖，后者说明模型极不稳定。

### 指标选择决策表

| 业务场景 | 首选指标 | 理由 |
|---|---|---|
| 类别均衡分类 | Accuracy + F1 | 直观 |
| 欺诈/异常检测 | **PR-AUC + Recall@固定精确率** | 准确率与 ROC-AUC 均会虚高 |
| 医疗筛查 | **Recall**（保证不漏） | 漏诊代价极高 |
| 垃圾邮件过滤 | **Precision**（保证不误杀） | 误杀正常邮件代价高 |
| 推荐/搜索排序 | NDCG / MAP / AUC | 关心排序质量 |
| 房价/销量预测 | RMSE + R² | 通用 |
| 有极端异常值的回归 | MAE | 抗异常值 |
| 多分类且类别不均 | macro-F1 | 平等对待每个类别 |
| 多分类且关心总体 | micro-F1 / Accuracy | 按样本加权 |

**macro 与 micro 的区别**：macro 对每个类别单独算指标再平均（小类别与大类别同等重要）；micro 把所有样本汇总后算（等价于 Accuracy）。**类别不平衡且关心小类别时用 macro。**

### 阈值优化：被严重低估的技巧

模型输出概率后，默认用 0.5 作为分界并不神圣。根据业务成本调整阈值，往往比换更复杂的模型收益更大，且成本几乎为零。

## 数学表述

| 符号 | 含义 |
|---|---|
| `TP/FP/FN/TN` | 混淆矩阵四格 |
| `P` | Precision |
| `R` | Recall |
| `FPR` | `FP/(FP+TN)` 假阳性率 |
| `TPR` | `TP/(TP+FN)` 真阳性率 = Recall |

```
Accuracy  = (TP+TN) / (TP+TN+FP+FN)
Precision = TP / (TP+FP)
Recall    = TP / (TP+FN)
F1        = 2PR / (P+R)
Fβ        = (1+β²)PR / (β²P + R)          β>1 偏向召回，β<1 偏向精确
R²        = 1 - Σ(y-ŷ)² / Σ(y-ȳ)²
```

**Fβ 的用途**：业务上召回比精确重要 2 倍时用 F2；反之用 F0.5。

## 关键参数

| 参数 | 作用 | 推荐值 |
|---|---|---|
| `test_size` | 测试集比例 | 0.2（大数据可 0.1） |
| `random_state` | 划分随机种子 | 固定值，保证可复现 |
| `stratify` | 分层划分 | 分类任务传 `y` |
| `n_splits` | 交叉验证折数 | 5（常规）；10（小数据）；3（训练慢时） |
| `shuffle` | KFold 是否打乱 | True（时序数据除外） |
| `average` | 多分类指标聚合 | `macro`（关心小类）/ `weighted` / `micro` |
| 决策阈值 | 概率转类别的分界 | 由业务成本或 F1/PR 曲线确定，不默认 0.5 |

## 适用条件

- 任何模型训练完成后
- 比较多个模型或超参数配置
- 向业务方汇报模型效果
- 上线前的最终验收

## 不适用条件

- **单一指标不能刻画模型全貌**。至少同时看混淆矩阵 + 2 个指标。
- **交叉验证在时序数据上不能随机划分**。
- **AUC 在极端不平衡（1:10000）时会虚高**，改用 PR-AUC 或 Recall@k。
- **离线指标不等于线上效果**。分布漂移、训练-服务偏斜会导致差异（见 KB-ENG-003）。
- **不要用测试集做任何决策**。包括"看到测试集分数低就换模型"——这已经泄漏了。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 先标准化再划分数据 | 测试集统计量泄漏进训练 | 先划分；预处理放进 Pipeline |
| 不平衡数据看准确率 | 全预测多数类也能 99% | 看 PR-AUC / Recall / F1 |
| 分类不用 `stratify` | 某类在测试集中样本极少，评估不稳 | 分类任务默认加 `stratify=y` |
| 用测试集调参 | 测试集失去无偏性 | 三分数据；测试集只用一次 |
| 只报均值不报标准差 | 掩盖了模型的不稳定性 | 报 `mean ± std` |
| 时序数据用 KFold | 用未来预测过去 | `TimeSeriesSplit` |
| 同一用户样本跨折 | 模型"认识"这个用户 | `GroupKFold` |
| 默认用 0.5 阈值 | 与业务成本无关 | 按 PR 曲线或成本矩阵优化阈值 |
| 认为 R² 必须在 [0,1] | 模型差于均值时为负 | 负 R² 是严重警告信号 |

## 最小代码模板

```python
import numpy as np
import pandas as pd
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     TimeSeriesSplit, GroupKFold, cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score, average_precision_score,
                             precision_recall_curve, roc_curve)

# ══ 正确的划分与预处理：全部放进 Pipeline ══
def build_safe_pipeline(model):
    """所有预处理必须在 Pipeline 内，否则交叉验证会泄漏。"""
    return Pipeline([("scaler", StandardScaler()), ("model", model)])

# ❌ 错误：先在全部数据上 fit
# X_all = StandardScaler().fit_transform(X)
# X_tr, X_te = train_test_split(X_all, ...)

# ✅ 正确：先划分，预处理进 Pipeline
# X_tr, X_te, y_tr, y_te = train_test_split(X, y, stratify=y, random_state=42)
# pipe = build_safe_pipeline(LogisticRegression()).fit(X_tr, y_tr)

# ══ 全面评估：一次输出所有关键信息 ═════════
def evaluate_classifier(y_true, y_pred, y_proba=None, labels=None):
    cm = confusion_matrix(y_true, y_pred)
    print("混淆矩阵:\n", cm)
    if cm.shape == (2, 2):
        tn, fp, fn, tp = cm.ravel()
        print(f"TN={tn} FP={fp}(误报) FN={fn}(漏报) TP={tp}")
    print("\n", classification_report(y_true, y_pred, target_names=labels, digits=4))
    if y_proba is not None:
        auc = roc_auc_score(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        pos_rate = np.mean(y_true)
        print(f"ROC-AUC = {auc:.4f}  (0.5 为随机)")
        print(f"PR-AUC  = {ap:.4f}  (基准 = 正样本比例 {pos_rate:.4f})")
        if pos_rate < 0.05:
            print("⚠ 正样本比例 < 5%：请以 PR-AUC 为主，ROC-AUC 可能虚高")
    return cm

# ══ 阈值优化：按业务成本选阈值 ═════════════
def optimize_threshold(y_true, y_proba, cost_fp=1.0, cost_fn=10.0):
    """按误报/漏报的相对成本找最优阈值。"""
    thresholds = np.linspace(0.01, 0.99, 99)
    best_t, best_cost = 0.5, float("inf")
    rows = []
    for t in thresholds:
        pred = (y_proba >= t).astype(int)
        tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
        total = fp * cost_fp + fn * cost_fn
        rows.append((t, tp, fp, fn, total))
        if total < best_cost:
            best_t, best_cost = t, total
    print(f"最优阈值 = {best_t:.2f}（总成本 {best_cost:.1f}，"
          f"FP成本={cost_fp} FN成本={cost_fn}）")
    return best_t, pd.DataFrame(rows, columns=["阈值","TP","FP","FN","总成本"])

# ══ 选对交叉验证策略 ═══════════════════════
def get_cv(task="classification", groups=None, time_series=False, n_splits=5):
    if time_series:
        return TimeSeriesSplit(n_splits=n_splits)          # 时序：绝不能打乱
    if groups is not None:
        return GroupKFold(n_splits=n_splits)               # 有分组：同组不跨折
    if task == "classification":
        return StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    from sklearn.model_selection import KFold
    return KFold(n_splits=n_splits, shuffle=True, random_state=42)

# ══ 交叉验证：同时看均值与标准差 ═══════════
def cv_report(pipe, X, y, cv, scoring=("accuracy", "f1_macro", "roc_auc")):
    res = cross_validate(pipe, X, y, cv=cv, scoring=list(scoring),
                         return_train_score=True, n_jobs=-1)
    for m in scoring:
        te, tr = res[f"test_{m}"], res[f"train_{m}"]
        gap = tr.mean() - te.mean()
        flag = " ⚠ 训练/验证差距大，疑似过拟合" if gap > 0.05 else ""
        print(f"{m:12s} 验证 {te.mean():.4f} ± {te.std():.4f} | "
              f"训练 {tr.mean():.4f}{flag}")
    return res
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-CORE-001 | 问题类型决定可用指标 |
| 相关 | KB-CORE-002 | 评估结果用于诊断偏差方差 |
| 相关 | KB-CORE-003 | 损失是优化目标，指标是评估目标，二者可以不同 |
| 相关 | KB-CORE-007 | 预处理必须在 Pipeline 内以防泄漏 |
| 相关 | KB-MATH-002 | 基础率谬误解释准确率陷阱 |
| 应用 | KB-NLP-007 | NLP 任务的专用指标 |
| 排错 | KB-ENG-004 | CV 与线上不一致的诊断 |

## 检索关键词

模型评估, model evaluation, 验证, validation, 训练集, training set, 验证集, validation set, 测试集, test set, 数据泄漏, data leakage, 混淆矩阵, confusion matrix, 准确率, accuracy, 精确率, precision, 召回率, recall, F1, Fbeta, ROC, AUC, PR曲线, PR-AUC, average precision, MAE, MSE, RMSE, R2, MAPE, 交叉验证, cross validation, K折, KFold, StratifiedKFold, TimeSeriesSplit, GroupKFold, 分层抽样, stratify, 阈值优化, threshold tuning, macro, micro
