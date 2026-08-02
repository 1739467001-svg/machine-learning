---
id: KB-CORE-007
title: 数据预处理与特征工程
category: 核心概念
subcategory: 数据处理
tags: [特征工程, 标准化, 缺失值, 异常值, 类别编码, 目标编码, 类别不平衡, Pipeline, 数据泄漏]
difficulty: 中级
prerequisites: [KB-CORE-006]
related: [KB-CORE-005, KB-CORE-008, KB-MATH-002, KB-ENG-002]
applicable_tasks: [数据预处理, 二分类, 多分类, 回归]
data_types: [结构化表格, 时间序列]
api: sklearn.compose.ColumnTransformer
updated: 2026-08-02
---

# 数据预处理与特征工程

## 一句话定义

特征工程是把原始数据转换成模型能有效利用的形式，在结构化数据项目中它通常占据 60%–80% 的工作量，且带来的效果提升远超超参数调优。

## 核心原理

### 优化优先级（经验共识）

```
1. 数据质量        ← 脏数据、标注错误
2. 数据量          ← 学习曲线判断
3. 特征工程        ← 通常提升 5%–20%
4. 模型选择        ← 匹配数据类型
5. 超参数调优      ← 通常提升 1%–3%
6. 模型融合        ← 通常提升 0.5%–1%
```

### 缺失值处理

**核心洞察：缺失本身可能是信息。** "收入"字段缺失的用户可能是不愿透露的高收入群体，直接填中位数会抹掉这个信号。

| 缺失率 | 建议策略 |
|---|---|
| < 5% | 中位数/众数填充 |
| 5%–30% | 填充 **+ 增加 `_is_missing` 标记特征** |
| 30%–60% | 评估重要性；用模型预测填充或丢弃 |
| > 60% | 通常丢弃；或只保留 `_is_missing` 信号 |

| 填充方法 | 适用 | 注意 |
|---|---|---|
| 中位数 | 数值列（默认） | 比均值抗异常值 |
| 众数 | 类别列 | 可能引入偏差 |
| 常量（如 "未知"） | 类别列，缺失有含义时 | 让模型自己学 |
| 前后向填充 | 时序数据 | 只能用过去的值填充（`ffill`） |
| 模型预测 | 重要且缺失率高的列 | 成本高；注意不要用标签 |
| **不填充** | **树模型（LightGBM/XGBoost）** | 原生支持 NaN，自动学习分支方向 |

### 异常值处理

**关键判断：是"错误数据"还是"真实极端值"？**

```
发现异常值
    │
业务上可能吗？
  ┌─┴─┐
不可能  可能
（年龄200）（超高收入）
  │       │
数据错误  真实极端值
  │       │
删除或    ▸ 保留（树模型不受影响）
置 NaN    ▸ 截断到分位数（线性模型/神经网络）
          ▸ 对数变换压缩量级
          ▸ 单独建模（若是重要群体）
```

**核心原则：不要无脑删除异常值。** 在欺诈检测、故障预测中，**异常值恰恰是要找的目标**，删掉等于删掉正样本。

### 数值特征变换

| 变换 | 何时用 | 注意 |
|---|---|---|
| **StandardScaler** | 默认；线性模型/NN/距离算法必需 | 对异常值敏感 |
| **MinMaxScaler** | 需要固定 [0,1] 范围 | 对异常值极敏感 |
| **RobustScaler** | 有较多异常值 | 用中位数与 IQR |
| **对数变换 `log1p`** | 长尾分布（收入、金额、播放量） | 用 `log1p` 而非 `log`（处理 0）；预测后用 `expm1` 还原 |
| **QuantileTransformer** | 强制变正态 | 破坏原始尺度含义 |
| **分箱** | 捕捉非线性；增强鲁棒性 | 损失信息量 |

**标签变换**：回归任务中标签本身长尾（房价、销量）时，对**标签**做 `log1p` 往往大幅提升效果。评估时必须还原回原空间再算指标。

**哪些模型需要缩放**：

| 需要 | 不需要 |
|---|---|
| 线性/逻辑回归（梯度版）、SVM、KNN、K-Means、PCA、神经网络 | 决策树、随机森林、GBDT/XGBoost/LightGBM |

### 类别特征编码

| 编码 | 原理 | 适用 | 陷阱 |
|---|---|---|---|
| **标签编码** | 类别→整数 | **树模型**、有序类别 | 线性模型会误认为有大小关系 |
| **独热编码** | 每类一个 0/1 列 | 线性模型/NN，类别少（<15） | 高基数时维度爆炸 |
| **目标编码** | 用该类下标签均值 | **高基数**（城市、商品ID） | **极易泄漏，必须 K 折 + 平滑** |
| **频次编码** | 用出现次数 | 高基数且频次有意义 | 不同类频次相同时冲突 |
| **Embedding** | 学低维稠密向量 | 深度学习、超高基数 | 需要足够数据 |

**有序 vs 无序**：教育程度（小学<初中<高中<本科）是有序的，应按顺序编码；城市是无序的，不能用 0/1/2，否则模型会认为"上海=2 > 北京=1"。

**目标编码的泄漏与解法**：直接用全部训练数据算每个类别的标签均值，会让每个样本的编码值包含它自己的标签——模型直接看到答案。必须用 K 折方式：每一折的编码值只用其他折的数据计算，并加贝叶斯平滑防止小样本类别得到极端值。

### 时间特征

时间列是特征金矿，绝不能只当数字：

- 基础分解：年、月、日、小时、星期几、季度、是否周末、是否节假日
- **周期编码**：`sin(2πh/24)`, `cos(2πh/24)` —— 让模型知道 23 点与 0 点相邻
- 时间差：距上次行为天数、账户存续时长
- 滚动统计：近 7/30 天的均值、最大值、计数（**注意只能用过去的数据**）

### 特征构造：从业务理解出发

| 思路 | 例子 |
|---|---|
| 比值/差值 | BMI = 体重/身高²；利润率 |
| 聚合统计 | 用户历史订单均价、商品被购买次数 |
| 时间差 | 距上次购买天数 |
| 组内排名 | 该用户消费在同城的百分位 |
| 计数 | 近 7 天登录次数 |

**RFM 框架**（用户特征的经典组合）：Recency 最近消费距今、Frequency 消费频率、Monetary 消费金额。

### 特征选择

| 类别 | 方法 | 速度 | 效果 |
|---|---|---|---|
| **过滤法** | 方差阈值、互信息、卡方、相关系数 | 快 | 一般 |
| **包裹法** | RFE 递归消除 | 慢 | 好 |
| **嵌入法** | L1 正则、树重要性、**排列重要性** | 中 | **推荐** |

**实用顺序**：① 删方差≈0 的特征 → ② 删相关性>0.95 的冗余特征 → ③ 用排列重要性排序保留 Top N → ④ **用交叉验证确认删除后效果没变差**。

### 类别不平衡

| 方法 | 成本 | 效果 | 推荐度 |
|---|---|---|---|
| **换指标**（看 PR-AUC/Recall 而非 Accuracy） | 零 | 根本性 | ★★★ 第一步 |
| **调整决策阈值** | 零 | 立竿见影 | ★★★ 必做 |
| **类别权重** `class_weight="balanced"` | 零 | 好 | ★★★ 首选 |
| 过采样 SMOTE | 中 | 视情况 | ★★ |
| 欠采样 | 低 | 丢信息 | ★ 数据极多时 |

**SMOTE 必须放在 Pipeline 内**，否则会造成严重泄漏——测试集里会出现从训练样本合成的"亲戚"，评估结果可能从 0.75 虚高到 0.95。

## 数学表述

| 变换 | 公式 |
|---|---|
| 标准化 | `x' = (x - μ) / σ` |
| Min-Max | `x' = (x - min) / (max - min)` |
| 稳健缩放 | `x' = (x - median) / IQR` |
| 对数变换 | `x' = log(1 + x)`，逆变换 `x = exp(x') - 1` |
| 周期编码 | `x_sin = sin(2πx/T)`, `x_cos = cos(2πx/T)` |

**带平滑的目标编码**：

```
                 mean_c · n_c  +  global_mean · m
encoding(c) =  ────────────────────────────────────
                        n_c + m
```

`n_c` 是类别 c 的样本数，`m` 是平滑系数。`n_c` 越小，编码值越向全局均值收缩。

**IQR 异常值边界**：`[Q1 - k·IQR, Q3 + k·IQR]`，`IQR = Q3 - Q1`，`k` 常取 1.5 或 3.0。

## 关键参数

| 参数 | 所属 | 作用 | 推荐值 |
|---|---|---|---|
| `strategy` | SimpleImputer | 填充策略 | 数值 `median`；类别 `most_frequent` 或 `constant` |
| `handle_unknown` | OneHotEncoder | 未见类别的处理 | **`"ignore"`（上线必须加）** |
| `min_frequency` | OneHotEncoder | 低频类别合并 | 10 或 0.01 |
| `threshold` | VarianceThreshold | 方差下限 | 0.0（删常量列）~ 0.01 |
| 平滑系数 `m` | 目标编码 | 向全局均值收缩强度 | 10 ~ 50 |
| `n_splits` | 目标编码 K 折 | 折数 | 5 |
| `k` | IQR 异常检测 | 边界系数 | 1.5（温和）/ 3.0（严格） |
| `sampling_strategy` | SMOTE | 采样后正负比 | 0.3 ~ 1.0（不必总是 1:1） |

## 适用条件

- 任何结构化数据建模项目（必经步骤）
- 模型效果不佳且已排除数据泄漏时的首要改进方向
- 特征数量远大于样本数时（需要特征选择）
- 存在缺失、异常、不平衡等数据质量问题

## 不适用条件

- **不要对树模型做标准化**。无效且浪费时间。
- **不要对 LightGBM/XGBoost 手动填充缺失值**。它们原生处理 NaN 且通常效果更好。
- **不要在深度学习图像/文本任务上套用表格特征工程**。深度模型的价值就在于自动学特征。
- **不要无脑做特征交叉**。`PolynomialFeatures(degree=2)` 会让 10 个特征变 65 个，3 阶变 285 个；树模型本身能学交互，通常不需要手动交叉。
- **特征不是越多越好**。更少的特征意味着训练更快、更不易过拟合、线上特征计算成本更低。

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 在全部数据上 fit scaler | 测试集统计量泄漏 | 训练集 `fit_transform`，其他 `transform`；用 Pipeline |
| 目标编码不用 K 折 | 每个样本编码含自身标签 | K 折 + 贝叶斯平滑 |
| 先 SMOTE 再划分数据集 | 合成样本跨越训练/测试边界 | 用 `imblearn.Pipeline` |
| 对标签列做异常值处理 | 篡改了要预测的答案 | 只处理特征列 |
| 无序类别用标签编码喂线性模型 | 模型会认为类别间有大小关系 | 独热编码 |
| 时间特征直接用 0–23 的小时数 | 模型认为 23 与 0 相距很远 | sin/cos 周期编码 |
| `OneHotEncoder` 不设 `handle_unknown` | 线上遇到新类别直接报错 | 设 `"ignore"` |
| 滚动统计特征用了未来数据 | 时间泄漏 | 严格用 `shift(1)` 后再滚动 |
| 用均值填充长尾特征 | 均值被极端值拉偏 | 用中位数 |
| 只看相关系数做特征筛选 | 漏掉非线性关系 | 补充互信息（见 KB-MATH-005） |

## 最小代码模板

```python
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.model_selection import KFold, cross_val_score

# ══ 完整预处理 Pipeline：防泄漏的唯一可靠方式 ══
def build_preprocessor(numeric_features, categorical_features):
    numeric_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),      # 中位数抗异常值
        ("scaler", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="缺失")),
        ("onehot", OneHotEncoder(handle_unknown="ignore",   # ★ 上线必须
                                 min_frequency=10,          # 低频类别合并
                                 sparse_output=False)),
    ])
    return ColumnTransformer([
        ("num", numeric_pipe, numeric_features),
        ("cat", categorical_pipe, categorical_features),
    ], remainder="drop")

# 整个流程可安全地做交叉验证与网格搜索
# full = Pipeline([("prep", build_preprocessor(num, cat)), ("model", clf)])
# cross_val_score(full, X_train, y_train, cv=5, scoring="roc_auc")

# ══ 缺失值诊断：缺失是否与标签相关 ═════════
def diagnose_missing(df, target_col):
    """若缺失与标签相关，说明"是否缺失"本身是有用特征。"""
    out = []
    for col in df.columns:
        if col == target_col or df[col].isnull().sum() == 0:
            continue
        miss = df[col].isnull()
        rate_m = df.loc[miss, target_col].mean()
        rate_n = df.loc[~miss, target_col].mean()
        out.append({"特征": col, "缺失率": round(miss.mean(), 4),
                    "缺失时标签均值": round(rate_m, 4),
                    "未缺失时标签均值": round(rate_n, 4),
                    "差异": round(abs(rate_m - rate_n), 4)})
    res = pd.DataFrame(out).sort_values("差异", ascending=False)
    strong = res[res["差异"] > 0.05]
    if len(strong):
        print("以下特征的缺失与标签强相关，建议增加 _is_missing 标记特征:")
        print(strong.to_string(index=False))
    return res

# ══ 安全的目标编码：K 折 + 贝叶斯平滑 ═══════
def target_encode_cv(train_series, target, test_series=None,
                     n_splits=5, smoothing=20, random_state=42):
    """避免"用自己的标签编码自己"造成的泄漏。"""
    global_mean = target.mean()
    oof = np.full(len(train_series), np.nan)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=random_state)

    for tr_idx, val_idx in kf.split(train_series):
        stats = target.iloc[tr_idx].groupby(train_series.iloc[tr_idx]).agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / \
                   (stats["count"] + smoothing)
        oof[val_idx] = train_series.iloc[val_idx].map(smoothed).fillna(global_mean).values

    result = {"train": oof}
    if test_series is not None:
        stats = target.groupby(train_series).agg(["mean", "count"])
        smoothed = (stats["mean"] * stats["count"] + global_mean * smoothing) / \
                   (stats["count"] + smoothing)
        result["test"] = test_series.map(smoothed).fillna(global_mean).values
    return result

# ══ 时间特征：含周期编码 ═══════════════════
def extract_time_features(df, time_col, drop_original=True):
    t = pd.to_datetime(df[time_col])
    out = df.copy()
    out[f"{time_col}_year"] = t.dt.year
    out[f"{time_col}_month"] = t.dt.month
    out[f"{time_col}_day"] = t.dt.day
    out[f"{time_col}_hour"] = t.dt.hour
    out[f"{time_col}_dow"] = t.dt.dayofweek
    out[f"{time_col}_is_weekend"] = (t.dt.dayofweek >= 5).astype(int)
    # ★ 周期编码：让模型知道 23 点和 0 点相邻
    out[f"{time_col}_hour_sin"] = np.sin(2 * np.pi * t.dt.hour / 24)
    out[f"{time_col}_hour_cos"] = np.cos(2 * np.pi * t.dt.hour / 24)
    out[f"{time_col}_month_sin"] = np.sin(2 * np.pi * t.dt.month / 12)
    out[f"{time_col}_month_cos"] = np.cos(2 * np.pi * t.dt.month / 12)
    out[f"{time_col}_days_since"] = (t - t.min()).dt.days
    if drop_original:
        out = out.drop(columns=[time_col])
    return out

# ══ 删除冗余特征：高相关对 ═════════════════
def drop_correlated(X, threshold=0.95):
    corr = X.corr().abs()
    upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
    to_drop = [c for c in upper.columns if (upper[c] > threshold).any()]
    print(f"删除 {len(to_drop)} 个高相关冗余特征: {to_drop[:10]}")
    return X.drop(columns=to_drop), to_drop

# ══ 类别不平衡：SMOTE 必须在 Pipeline 内 ═══
# from imblearn.pipeline import Pipeline as ImbPipeline
# from imblearn.over_sampling import SMOTE
# pipe = ImbPipeline([("prep", preprocessor),
#                     ("smote", SMOTE(random_state=42)),   # 只对每折的训练部分采样
#                     ("model", model)])
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-CORE-006 | 必须先理解数据泄漏才能正确做预处理 |
| 相关 | KB-CORE-005 | 正则化前必须标准化 |
| 相关 | KB-CORE-008 | 特征工程与调参共同构成优化流程 |
| 相关 | KB-MATH-002 | 分布判断决定填充与变换策略 |
| 相关 | KB-MATH-005 | 互信息用于非线性特征筛选 |
| 应用 | KB-ALGO-008 | 树模型不需要标准化、原生处理缺失 |

## 检索关键词

数据预处理, preprocessing, 特征工程, feature engineering, 缺失值, missing value, 插补, imputation, 异常值, outlier, IQR, 标准化, standardization, StandardScaler, 归一化, MinMaxScaler, RobustScaler, 对数变换, log transform, log1p, 分箱, binning, 独热编码, one-hot, 标签编码, label encoding, 目标编码, target encoding, mean encoding, 频次编码, 特征交叉, feature interaction, 特征选择, feature selection, 排列重要性, permutation importance, 类别不平衡, class imbalance, SMOTE, 过采样, 欠采样, Pipeline, ColumnTransformer, 周期编码, cyclical encoding, RFM
