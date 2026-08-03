---
id: KB-ALGO-004
title: 朴素贝叶斯
category: 经典算法
subcategory: 概率模型
tags: [监督学习, 分类, 概率模型, 生成式模型, 贝叶斯公式, 文本分类, 拉普拉斯平滑]
difficulty: 入门
prerequisites: [KB-MATH-002]
related: [KB-ALGO-002, KB-NLP-002, KB-CORE-006]
applicable_tasks: [二分类, 多分类]
data_types: [结构化表格, 文本]
api: sklearn.naive_bayes.MultinomialNB
updated: 2026-08-02
---

# 朴素贝叶斯

## 一句话定义

朴素贝叶斯用贝叶斯公式计算样本属于每个类别的后验概率，并"朴素地"假设所有特征相互独立——这个假设几乎总是错的，但模型效果往往出奇地好。

## 核心原理

### 贝叶斯决策

```
                P(x | c) · P(c)
P(c | x) =  ─────────────────────
                    P(x)
```

预测时 `P(x)` 对所有类别相同，可忽略：

```
ŷ = argmax_c  P(c) · P(x | c)
```

### "朴素"假设

直接估计 `P(x|c) = P(x₁,x₂,...,x_d | c)` 需要指数级的数据量。朴素假设把它分解：

```
P(x | c) ≈ ∏ⱼ P(xⱼ | c)
```

即**给定类别后，各特征条件独立**。

**这个假设在现实中几乎总是错的**——文本中"机器"与"学习"显然相关。但模型仍然有效，原因是：分类只需要**正确的排序**（哪个类别概率最大），不需要概率值精确。即使概率估计有偏，argmax 往往仍然正确。

**代价**：输出的概率**校准很差**，通常过度自信（接近 0 或 1）。若下游需要可信的概率值，需重新校准或改用逻辑回归。

### 三种变体

| 变体 | 假设的 `P(xⱼ|c)` 分布 | 输入特征 | 典型场景 |
|---|---|---|---|
| **GaussianNB** | 高斯分布 | 连续数值 | 一般数值数据 |
| **MultinomialNB** | 多项分布 | **非负计数/频次** | **文本分类（词频/TF-IDF）** |
| **BernoulliNB** | 伯努利分布 | 二值 (0/1) | 文本分类（词是否出现）；短文本 |
| ComplementNB | 多项分布的补集形式 | 计数 | **类别不平衡的文本分类** |

### 拉普拉斯平滑（必需）

若某个词在训练集的某个类别中从未出现，`P(词|类) = 0`，整个连乘变成 0，无论其他证据多强。

```
                count(xⱼ, c) + α
P(xⱼ | c) = ──────────────────────────
              count(c) + α · V
```

`α = 1` 是拉普拉斯平滑，`0 < α < 1` 是 Lidstone 平滑。**sklearn 默认 `alpha=1.0`，不要设为 0**。

### 对数概率防下溢

连乘几百个小概率会下溢为 0。实现时取对数把乘法变加法：

```
log P(c|x) ∝ log P(c) + Σⱼ log P(xⱼ | c)
```

sklearn 内部已如此实现。

### 生成式 vs 判别式

| | 朴素贝叶斯（生成式） | 逻辑回归（判别式） |
|---|---|---|
| 建模对象 | 联合分布 `P(x, y)` | 条件分布 `P(y\|x)` |
| 小数据表现 | **更好**（先验起正则作用） | 较差 |
| 大数据表现 | 受限于独立假设 | **更好** |
| 训练速度 | **极快**（一次统计） | 需迭代优化 |
| 增量更新 | **天然支持** `partial_fit` | 需重训或在线学习 |
| 概率校准 | 差（过度自信） | **好** |
| 能生成新样本 | 是 | 否 |

**经验结论**：数据量小时朴素贝叶斯常胜过逻辑回归；数据量增大后逻辑回归反超。

## 数学表述

| 符号 | 含义 |
|---|---|
| `P(c)` | 类别先验，用类别频率估计 |
| `P(xⱼ\|c)` | 类条件概率 |
| `α` | 平滑系数 |
| `V` | 特征数（多项式模型中为词表大小） |

**GaussianNB** 的类条件概率：

```
P(xⱼ | c) = (1/√(2πσ²_{c,j})) · exp( -(xⱼ - μ_{c,j})² / (2σ²_{c,j}) )
```

参数 `μ_{c,j}`、`σ²_{c,j}` 直接用该类样本的均值和方差估计——**训练就是做统计，没有迭代优化**。

## 关键参数

| 参数 | 变体 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|---|
| `alpha` | Multinomial/Bernoulli | 平滑系数 | 更平滑，趋向均匀 | 更贴合训练数据 | **1.0**；小词表可试 0.1 |
| `fit_prior` | Multinomial/Bernoulli | 是否学习类先验 | — | — | True；类别不平衡但测试集平衡时设 False |
| `class_prior` | 全部 | 手动指定先验 | — | — | 通常留空 |
| `var_smoothing` | Gaussian | 方差平滑 | 更稳定 | — | 1e-9 |
| `binarize` | Bernoulli | 二值化阈值 | — | — | 0.0 |

## 适用条件

- **文本分类的强基线**（垃圾邮件、情感分析、新闻分类）
- 训练数据量少
- 特征维度极高且稀疏（词袋/TF-IDF）
- 需要极快的训练与推理速度
- 需要增量学习（`partial_fit` 支持流式数据）
- 多分类任务（天然支持，无需 OvR）

## 不适用条件

- **特征间强相关** → 独立假设严重违背，效果下降（如高度共线的数值特征）
- **需要可信的概率输出** → 校准很差，需 `CalibratedClassifierCV`
- **连续特征分布明显非高斯** → GaussianNB 假设失效；先做变换或分箱
- **特征之间的交互是关键信号** → 朴素假设无法建模交互
- **数据量充足且追求最高精度** → 逻辑回归或 GBDT 通常更好

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 设 `alpha=0` | 未见过的特征导致概率为 0 | 保持 `alpha≥0.1` |
| 对负值特征用 MultinomialNB | 多项模型要求非负 | 用 GaussianNB 或先做非负变换 |
| 直接使用输出概率做决策 | 校准很差，过度自信 | 用 `CalibratedClassifierCV` 或只用排序 |
| 认为独立假设成立才能用 | 假设违背时通常仍能work | 以实验结果为准 |
| 用 GaussianNB 处理长尾特征 | 高斯假设失效 | 先对数变换或改用分箱 + Multinomial |
| 文本分类不去停用词也不设 min_df | 噪声词稀释信号 | 配合 CountVectorizer 的参数调优 |

## 最小代码模板

```python
import numpy as np
from sklearn.naive_bayes import MultinomialNB, GaussianNB, BernoulliNB, ComplementNB
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.metrics import classification_report
from sklearn.calibration import CalibratedClassifierCV

# ══ 文本分类：朴素贝叶斯的主场 ═════════════
def build_text_nb(chinese=False, use_tfidf=True, alpha=1.0):
    if chinese:
        import jieba
        tokenizer = jieba.lcut
        stop_words = None
    else:
        tokenizer, stop_words = None, "english"
    Vec = TfidfVectorizer if use_tfidf else CountVectorizer
    vec = Vec(tokenizer=tokenizer, stop_words=stop_words,
              ngram_range=(1, 2), min_df=2, max_df=0.9)
    return make_pipeline(vec, MultinomialNB(alpha=alpha))

# clf = build_text_nb(chinese=True).fit(train_texts, train_labels)
# print(classification_report(test_labels, clf.predict(test_texts)))

# ══ 变体选择 ═══════════════════════════════
VARIANTS = {
    "GaussianNB":   (GaussianNB(),           "连续数值特征"),
    "MultinomialNB":(MultinomialNB(alpha=1), "非负计数（词频/TF-IDF）"),
    "BernoulliNB":  (BernoulliNB(alpha=1),   "二值特征、短文本"),
    "ComplementNB": (ComplementNB(alpha=1),  "不平衡的文本分类"),
}
for name, (model, desc) in VARIANTS.items():
    print(f"{name:15s} → {desc}")

# ══ 平滑系数的影响 ═════════════════════════
def tune_alpha(X, y, alphas=(0.001, 0.01, 0.1, 0.5, 1.0, 2.0, 5.0)):
    for a in alphas:
        s = cross_val_score(MultinomialNB(alpha=a), X, y, cv=5, scoring="f1_macro")
        print(f"alpha={a:<6} F1={s.mean():.4f} ± {s.std():.4f}")
# alpha 太小 → 对未见特征过度惩罚；太大 → 趋向均匀分布，欠拟合

# ══ 概率校准：朴素贝叶斯的输出需要修正 ═════
def calibrate_nb(X_tr, y_tr, X_te, y_te):
    raw = MultinomialNB().fit(X_tr, y_tr)
    cal = CalibratedClassifierCV(MultinomialNB(), method="isotonic", cv=5)
    cal.fit(X_tr, y_tr)

    from sklearn.calibration import calibration_curve
    for name, m in [("原始 NB", raw), ("校准后", cal)]:
        p = m.predict_proba(X_te)[:, 1]
        frac, mean_p = calibration_curve(y_te, p, n_bins=10)
        err = np.abs(frac - mean_p).mean()
        print(f"{name:10s} 校准误差 {err:.4f}  "
              f"概率分布: [{p.min():.3f}, {p.max():.3f}]")
    return cal
# 原始 NB 的概率通常聚集在 0 和 1 附近（过度自信）

# ══ 增量学习：流式数据 ═════════════════════
def incremental_train(batches, classes):
    """朴素贝叶斯天然支持增量更新，适合数据流场景。"""
    clf = MultinomialNB(alpha=1.0)
    for i, (Xb, yb) in enumerate(batches):
        clf.partial_fit(Xb, yb, classes=classes)     # 首次必须传 classes
        print(f"批次 {i+1} 完成，已见 {clf.class_count_.sum():.0f} 个样本")
    return clf

# ══ 查看最有区分度的特征 ═══════════════════
def top_features_per_class(nb_model, vectorizer, n=15):
    """输出每个类别下对数概率最高的词——可解释性检查。"""
    names = np.array(vectorizer.get_feature_names_out())
    for i, cls in enumerate(nb_model.classes_):
        top = np.argsort(nb_model.feature_log_prob_[i])[-n:][::-1]
        print(f"\n类别 [{cls}] 最具代表性的词:")
        print("  " + ", ".join(names[top]))
# 若出现明显不合理的词，说明数据有噪声或需要调整 min_df/停用词
```

## 复杂度

| 操作 | 时间 | 空间 |
|---|---|---|
| 训练 | **O(nd)**，单次遍历 | O(cd) |
| 预测 | O(cd) | O(cd) |

`c` 为类别数。训练极快是它作为基线的重要优势。

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-002 | 直接建立在贝叶斯公式上 |
| 对比 | KB-ALGO-002 | 生成式 vs 判别式的经典对照 |
| 应用 | KB-NLP-002 | 与词袋/TF-IDF 组合是文本分类经典方案 |
| 相关 | KB-CORE-006 | 概率校准的评估 |

## 检索关键词

朴素贝叶斯, naive bayes, 贝叶斯分类器, 条件独立, conditional independence, 高斯朴素贝叶斯, GaussianNB, 多项式朴素贝叶斯, MultinomialNB, 伯努利, BernoulliNB, ComplementNB, 拉普拉斯平滑, laplace smoothing, 加性平滑, additive smoothing, alpha, 先验概率, prior, 后验概率, posterior, 生成式模型, generative, 判别式模型, discriminative, 文本分类, 垃圾邮件, 概率校准, 增量学习, partial_fit
