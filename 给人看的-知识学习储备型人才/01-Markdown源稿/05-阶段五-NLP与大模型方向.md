---
title: "阶段五：NLP 与大模型方向（第 29–36 周）"
subtitle: "《知识学习储备型人才》系列 · 第 05 册"
author: "学习规划文档"
date: "2026-08"
lang: zh-CN
---

# 阶段总览

| 项目 | 内容 |
|---|---|
| **周次** | 第 29–36 周 |
| **总时长** | 约 96 小时（每周 12 小时 × 8 周） |
| **前置要求** | 完成阶段四，会用 PyTorch 训练和调试模型 |
| **核心目标** | 掌握文本处理全链路；理解 Transformer 与 LLM 原理；能搭建可用的 NLP 系统 |
| **能力等级** | L3+ → L4（有方向性专长） |
| **交付物** | D6：文本分类器（预训练模型微调）；D7：RAG 问答系统 |
| **对应知识库** | `KB-NLP-001` ~ `KB-NLP-007` |

## NLP 技术演进的四个时代

理解这条脉络，你就理解了为什么现在的技术长这样。

```
第一代：规则与统计（1950s–2000s）
   词袋模型、TF-IDF、N-gram 语言模型
   问题：无法理解语义，"苹果手机"和"苹果水果"是同一个词
        ↓
第二代：词向量（2013–2017）
   Word2Vec、GloVe —— 用稠密向量表示词义
   突破：向量运算能捕捉语义关系
   问题：一个词只有一个固定向量，无法处理一词多义
        ↓
第三代：预训练 + 微调（2018–2020）
   ELMo → BERT → RoBERTa —— 上下文相关的动态词向量
   突破：先在海量文本上预训练，再用少量标注数据微调
   范式：一个预训练模型 + N 个下游任务
        ↓
第四代：大语言模型（2020–至今）
   GPT-3 → ChatGPT → Claude/GPT-4 等
   突破：规模效应带来涌现能力；用提示词就能完成任务，无需微调
   范式：一个模型 + 提示工程 + 检索增强 + 工具调用
```

**重要认知**：第四代没有淘汰前三代。在实际工程中：
- 简单文本分类，TF-IDF + 逻辑回归可能就够了，且快 1000 倍、成本几乎为零
- 中等难度任务，微调一个小型预训练模型往往性价比最高
- 复杂推理、开放域生成，才需要用大模型

**选型能力比追新更重要。**

---

# 第 29 周　NLP 基础与文本预处理（12 小时）

对应知识库：`KB-NLP-001`

## 29.1 NLP 的典型任务

| 任务类型 | 具体任务 | 输入 → 输出 | 典型应用 |
|---|---|---|---|
| **文本分类** | 情感分析、垃圾邮件、意图识别 | 一段文本 → 一个类别 | 评论分析、客服路由 |
| **序列标注** | 命名实体识别 NER、分词、词性标注 | 一段文本 → 每个词一个标签 | 信息抽取、简历解析 |
| **文本对任务** | 语义相似度、自然语言推理 | 两段文本 → 关系/分数 | 搜索、去重、问答匹配 |
| **文本生成** | 摘要、翻译、对话、续写 | 文本 → 文本 | 内容创作、机器翻译 |
| **抽取式问答** | 从文档中找答案片段 | 问题+文档 → 答案位置 | 智能客服、文档问答 |
| **信息检索** | 语义搜索、召回 | 查询 → 相关文档排序 | 搜索引擎、RAG 的检索环节 |

## 29.2 文本预处理管道

```python
import re
import unicodedata

def clean_text(text, lower=True, remove_url=True, remove_html=True,
               remove_emoji=False, normalize_space=True):
    """通用文本清洗。注意：不是所有步骤都适合所有任务。"""
    if not isinstance(text, str):
        return ""

    # Unicode 规范化：把全角字符、组合字符统一
    text = unicodedata.normalize("NFKC", text)

    if remove_html:
        text = re.sub(r"<[^>]+>", " ", text)
    if remove_url:
        text = re.sub(r"https?://\S+|www\.\S+", " ", text)
        text = re.sub(r"\S+@\S+\.\S+", " ", text)          # 邮箱
    if remove_emoji:
        emoji_pattern = re.compile(
            "[" "\U0001F600-\U0001F64F" "\U0001F300-\U0001F5FF"
            "\U0001F680-\U0001F6FF" "\U0001F1E0-\U0001F1FF" "]+", flags=re.UNICODE)
        text = emoji_pattern.sub(" ", text)
    if lower:
        text = text.lower()
    if normalize_space:
        text = re.sub(r"\s+", " ", text).strip()
    return text
```

**关键判断：哪些清洗步骤该做，取决于任务。**

| 步骤 | 情感分析 | 命名实体识别 | 用 BERT 时 |
|---|---|---|---|
| 转小写 | 可以 | **不要**（大写是实体的重要线索） | 看模型是否 cased |
| 去标点 | **不要**（"!!!"表达强烈情绪） | 不要 | 不要 |
| 去表情符号 | **不要**（表情是强情感信号） | 可以 | 不要 |
| 去停用词 | 传统方法可以 | 不要 | **不要** |

**用预训练模型（BERT 等）时，原则是"少做清洗"**——模型在预训练时见过的就是自然文本，过度清洗反而制造了分布差异。只需要去掉 HTML 标签、URL 这类明显的噪声。

## 29.3 中英文分词

```python
# ── 英文：按空格 + 标点切分即可 ──────────────
import re
text = "Machine learning isn't magic — it's math!"
tokens = re.findall(r"\b\w+(?:'\w+)?\b", text.lower())
print(tokens)   # ['machine', 'learning', "isn't", 'it's', 'math']

# ── 中文：需要专门的分词工具 ──────────────────
# pip install jieba
import jieba

text = "机器学习是人工智能的一个重要分支"
print("精确模式:", "/".join(jieba.cut(text)))
print("搜索模式:", "/".join(jieba.cut_for_search(text)))

# 加入领域词典，解决专业术语被切碎的问题
jieba.add_word("机器学习")
jieba.add_word("自然语言处理")
jieba.load_userdict("my_dict.txt")     # 批量加载

# 词性标注
import jieba.posseg as pseg
for word, flag in pseg.cut("小明在北京大学学习机器学习"):
    print(f"{word}({flag})", end=" ")
# n=名词 v=动词 nr=人名 ns=地名 nt=机构名
```

**中文分词的难点是歧义**：
- "结婚/的/和尚/未/结婚/的" vs "结婚/的/和/尚未/结婚/的"
- "南京市/长江大桥" vs "南京/市长/江大桥"

**领域词典是解决专业文本分词问题最有效的手段。** 处理医疗、法律、金融文本时，务必先整理一份领域词表。

## 29.4 子词切分（现代 NLP 的实际做法）

**问题**：词表不可能覆盖所有词。遇到没见过的词（OOV）怎么办？

**解决方案：子词切分**。把词拆成更小的单元。

```
"unhappiness"  →  ["un", "happi", "ness"]
"机器学习"      →  ["机器", "学习"]  或  ["机", "器", "学", "习"]
```

| 算法 | 代表模型 | 特点 |
|---|---|---|
| **BPE** 字节对编码 | GPT 系列 | 从字符开始，反复合并最高频的相邻对 |
| **WordPiece** | BERT | 类似 BPE，但按似然度选择合并 |
| **SentencePiece** | T5、多语言模型 | 直接在原始文本上操作，语言无关 |

```python
# pip install transformers
from transformers import AutoTokenizer

tokenizer = AutoTokenizer.from_pretrained("bert-base-chinese")
text = "机器学习是人工智能的重要分支"
tokens = tokenizer.tokenize(text)
ids = tokenizer.encode(text)
print(f"分词: {tokens}")
print(f"ID: {ids}")
print(f"还原: {tokenizer.decode(ids)}")

# 看看英文的子词切分
tok_en = AutoTokenizer.from_pretrained("bert-base-uncased")
print(tok_en.tokenize("unbelievable tokenization"))
# ['un', '##bel', '##iev', '##able', 'token', '##ization']
# '##' 表示这是前一个子词的延续
```

**子词切分彻底解决了 OOV 问题**：任何词最差也能拆成字符。这是现代 NLP 模型的标准做法。

---

# 第 30 周　传统文本表示方法（12 小时）

对应知识库：`KB-NLP-002`

## 30.1 词袋模型与 TF-IDF

**词袋（Bag of Words）**：把文本表示成"每个词出现了几次"的向量，完全忽略词序。

**TF-IDF**：在词频基础上，降低常见词的权重。

```
TF-IDF(词w, 文档d) = TF(w,d) × IDF(w)

TF(w,d)  = 词w在文档d中的出现频率
IDF(w)   = log(总文档数 / 包含词w的文档数)
```

**直觉**：一个词在当前文档出现多次（TF高）、但在其他文档很少出现（IDF高），说明它对这篇文档有区分度。"的""是"这类词在所有文档都出现，IDF 接近 0，权重被压低。

```python
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
import jieba

def chinese_tokenizer(text):
    return jieba.lcut(text)

vectorizer = TfidfVectorizer(
    tokenizer=chinese_tokenizer,
    ngram_range=(1, 2),        # 同时使用一元词和二元词组
    min_df=3,                  # 至少在3个文档出现（过滤噪声词）
    max_df=0.9,                # 出现在90%以上文档的词丢弃（几乎无区分度）
    max_features=50000,
    sublinear_tf=True,         # 用 1+log(tf) 代替 tf，抑制高频词
)

clf = make_pipeline(vectorizer, LogisticRegression(max_iter=1000, C=1.0))
scores = cross_val_score(clf, texts, labels, cv=5, scoring="f1_macro")
print(f"TF-IDF + 逻辑回归 F1: {scores.mean():.4f} ± {scores.std():.4f}")
```

**这个基线极其重要。** 在很多实际文本分类任务上，TF-IDF + 逻辑回归能达到 BERT 90% 的效果，但：
- 训练时间：秒级 vs 小时级
- 推理速度：毫秒级 vs 百毫秒级
- 硬件需求：CPU vs GPU
- 可解释性：能直接看权重最大的词 vs 黑盒

**在做任何 NLP 项目时，先跑这个基线。** 如果它已经满足业务需求，就不要上大模型。

## 30.2 N-gram 与词序

词袋完全丢失了词序，"我喜欢你"和"你喜欢我"表示完全相同。N-gram 部分挽回了这个损失：

```python
# ngram_range=(1,2) 会同时提取：
# 一元词：["机器", "学习", "很", "有趣"]
# 二元词：["机器 学习", "学习 很", "很 有趣"]
```

**代价**：特征维度爆炸。二元词组的数量远超一元词。用 `min_df` 和 `max_features` 控制。

## 30.3 本周练习

用中文情感分析数据集（如 ChnSentiCorp 或电商评论）：

1. 用 CountVectorizer + 朴素贝叶斯建立基线
2. 换成 TF-IDF + 逻辑回归，对比效果
3. 调整 `ngram_range`、`min_df`、`max_features`，记录影响
4. 输出权重最大的 30 个正面词和负面词，检查是否符合直觉
5. 找出被错分的样本，分析原因（通常是反讽、否定、长距离依赖）

**第 5 步会让你直观理解词袋模型的局限**：它无法处理"这个产品一点也不好"中的否定，因为"好"这个词的权重是正的。

---

# 第 31 周　词向量（12 小时）

## 31.1 从 One-Hot 到分布式表示

**One-Hot 的问题**：
```
"猫" = [1, 0, 0, 0, ...]     维度 = 词表大小（几万到几十万）
"狗" = [0, 1, 0, 0, ...]     任意两个词的相似度都是 0
"车" = [0, 0, 1, 0, ...]     "猫"和"狗"、"猫"和"车"一样不相关
```

**词向量的思想**：用低维稠密向量表示词，语义相近的词向量也相近。

```
"猫" = [0.2, -0.4, 0.7, ...]     维度 = 100~300
"狗" = [0.3, -0.3, 0.6, ...]     与"猫"余弦相似度高
"车" = [-0.8, 0.1, -0.2, ...]    与"猫"余弦相似度低
```

**理论依据（分布假说）**：*"You shall know a word by the company it keeps."* —— 一个词的意思由它周围经常出现的词决定。"猫"和"狗"周围常出现"喂""可爱""宠物"，所以它们的向量相近。

## 31.2 Word2Vec 实操

```python
# pip install gensim
from gensim.models import Word2Vec
import jieba

# 语料：分好词的句子列表
sentences = [jieba.lcut(text) for text in corpus_texts]

model = Word2Vec(
    sentences,
    vector_size=200,       # 词向量维度
    window=5,              # 上下文窗口：看前后各5个词
    min_count=5,           # 词频低于5的词忽略
    sg=1,                  # 1=Skip-gram（用中心词预测上下文，小数据效果好）
                           # 0=CBOW（用上下文预测中心词，训练快）
    negative=10,           # 负采样数量
    epochs=10,
    workers=4,
)

# 找相似词
print(model.wv.most_similar("机器学习", topn=10))

# 著名的向量运算：国王 - 男人 + 女人 ≈ 女王
result = model.wv.most_similar(positive=["国王", "女人"], negative=["男人"], topn=3)
print(result)

# 计算相似度
print(model.wv.similarity("猫", "狗"))
print(model.wv.similarity("猫", "汽车"))

model.save("word2vec.model")
```

## 31.3 词向量的可视化

```python
from sklearn.manifold import TSNE
import matplotlib.pyplot as plt
import numpy as np

words = ["国王", "女王", "男人", "女人", "猫", "狗", "北京", "上海",
         "苹果", "香蕉", "汽车", "火车", "开心", "悲伤"]
words = [w for w in words if w in model.wv]
vecs = np.array([model.wv[w] for w in words])

# t-SNE 降到 2 维（比 PCA 更适合可视化高维语义空间）
coords = TSNE(n_components=2, perplexity=min(5, len(words)-1), random_state=42).fit_transform(vecs)

plt.figure(figsize=(10, 8))
plt.scatter(coords[:, 0], coords[:, 1], s=60)
for i, w in enumerate(words):
    plt.annotate(w, (coords[i, 0], coords[i, 1]), fontsize=12)
plt.title("词向量语义空间可视化")
plt.show()
```

你会看到语义相关的词聚在一起：动物一堆、城市一堆、水果一堆。

## 31.4 静态词向量的根本局限

```
"苹果发布了新手机"     ← 这里"苹果"是公司
"我买了一斤苹果"       ← 这里"苹果"是水果
```

**Word2Vec 给这两个"苹果"完全相同的向量。** 这就是"静态"词向量的局限——**一词一向量，无法处理一词多义**。

**解决方案：上下文相关的动态词向量**，即 BERT 等预训练模型做的事。同一个词在不同句子中会得到不同的向量。这是第 33 周的内容。

---

# 第 32 周　注意力机制与 Transformer（12 小时）

对应知识库：`KB-DL-007`

**这一周是整个 NLP 学习中理论密度最高的一周。** Transformer 是当前所有主流大模型的基础架构，值得投入时间彻底理解。

## 32.1 为什么需要注意力

RNN 处理序列有两个根本问题：

1. **必须串行**——第 t 步依赖第 t-1 步，无法并行，训练极慢
2. **长距离依赖衰减**——即使 LSTM，隔了几百个词的信息也会丢失

**注意力机制的思路**：处理某个词时，**直接看整个序列的所有词，按相关性加权**。不需要一步步传递。

```
处理"它"这个词时：
  "小猫追着球跑，因为 [它] 很好奇。"
        ↑                  │
        └──── 高注意力权重 ──┘
   "它"直接与"小猫"建立连接，距离多远都是一步到位
```

## 32.2 自注意力的计算

**三个概念（用图书馆检索类比）**：
- **Query（查询）**：我想找什么 —— 你脑子里的检索需求
- **Key（键）**：每本书的标签 —— 用来匹配查询
- **Value（值）**：每本书的内容 —— 匹配上之后真正取出的东西

```
Attention(Q, K, V) = softmax( QKᵀ / √d_k ) V
                              ↑        ↑     ↑
                          相似度   缩放  加权求和
```

**四步拆解**：
1. `QKᵀ` — 算每个查询和每个键的相似度（点积）
2. `/√d_k` — 缩放。维度大时点积会很大，导致 softmax 饱和、梯度极小
3. `softmax` — 把相似度变成和为 1 的权重
4. `× V` — 按权重对值加权求和

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import math

class MultiHeadAttention(nn.Module):
    """多头自注意力。教学实现，帮助理解 Transformer 的核心。"""

    def __init__(self, d_model=512, num_heads=8, dropout=0.1):
        super().__init__()
        assert d_model % num_heads == 0
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads          # 每个头的维度

        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, mask=None):
        B, L, D = x.shape                        # batch, seq_len, d_model

        # ① 线性变换后拆成多个头
        #    (B,L,D) -> (B,L,H,d_k) -> (B,H,L,d_k)
        Q = self.W_q(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        K = self.W_k(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)
        V = self.W_v(x).view(B, L, self.num_heads, self.d_k).transpose(1, 2)

        # ② 计算注意力分数 (B,H,L,d_k) @ (B,H,d_k,L) -> (B,H,L,L)
        scores = Q @ K.transpose(-2, -1) / math.sqrt(self.d_k)

        # ③ 掩码：padding 位置或未来位置设为 -inf，softmax 后权重为 0
        if mask is not None:
            scores = scores.masked_fill(mask == 0, float("-inf"))

        attn = self.dropout(F.softmax(scores, dim=-1))    # (B,H,L,L)

        # ④ 加权求和并合并多头
        out = attn @ V                                     # (B,H,L,d_k)
        out = out.transpose(1, 2).contiguous().view(B, L, D)
        return self.W_o(out), attn


# 验证
mha = MultiHeadAttention(d_model=512, num_heads=8)
x = torch.randn(4, 20, 512)      # 4个样本，每个20个token，每个token 512维
out, attn_weights = mha(x)
print(f"输出形状: {out.shape}")            # (4, 20, 512)
print(f"注意力权重形状: {attn_weights.shape}")  # (4, 8, 20, 20)
print(f"每行权重和: {attn_weights[0,0,0].sum():.4f}")  # 1.0
```

**为什么要"多头"**：不同的头可以关注不同类型的关系。有的头关注语法依赖（主谓），有的关注语义关联（指代），有的关注局部搭配。这类似 CNN 的多个卷积核学不同特征。

## 32.3 Transformer 完整架构

```
┌──────────────── Encoder Block（重复 N 次）────────────────┐
│                                                          │
│   输入 x                                                  │
│     │                                                    │
│     ├──────────────────┐                                 │
│     ▼                  │                                 │
│  多头自注意力            │ 残差连接                        │
│     │                  │                                 │
│     ▼                  │                                 │
│    (+)◄────────────────┘                                 │
│     │                                                    │
│     ▼                                                    │
│  层归一化 LayerNorm                                       │
│     │                                                    │
│     ├──────────────────┐                                 │
│     ▼                  │                                 │
│  前馈网络 FFN           │ 残差连接                         │
│  (Linear→GELU→Linear)  │                                 │
│     │                  │                                 │
│     ▼                  │                                 │
│    (+)◄────────────────┘                                 │
│     │                                                    │
│     ▼                                                    │
│  层归一化 LayerNorm                                       │
│     │                                                    │
│     ▼  输出                                               │
└──────────────────────────────────────────────────────────┘
```

**三个关键组件的作用**：

| 组件 | 作用 | 没有它会怎样 |
|---|---|---|
| **残差连接** | 让梯度能直接流到浅层 | 深层网络无法训练 |
| **层归一化** | 稳定每层的输入分布 | 训练不稳定，收敛慢 |
| **前馈网络** | 增加非线性变换能力 | 表达能力受限 |

## 32.4 位置编码：自注意力的补丁

**问题**：自注意力对所有位置一视同仁，打乱词序结果完全一样。但"我打你"和"你打我"意思不同。

**解决**：给每个位置加一个位置编码。

```python
class PositionalEncoding(nn.Module):
    """正弦位置编码（原始 Transformer 论文的方案）。"""

    def __init__(self, d_model, max_len=5000):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len).unsqueeze(1).float()
        div_term = torch.exp(torch.arange(0, d_model, 2).float() *
                             (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)     # 偶数维用 sin
        pe[:, 1::2] = torch.cos(position * div_term)     # 奇数维用 cos
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return x + self.pe[:, :x.size(1)]
```

现代模型多用 **RoPE（旋转位置编码）** 或 **ALiBi**，它们对长文本外推更友好。

## 32.5 三种架构变体

| 架构 | 代表模型 | 注意力方式 | 擅长任务 |
|---|---|---|---|
| **Encoder-only** | BERT、RoBERTa | 双向（能看到全文） | **理解类**：分类、NER、相似度 |
| **Decoder-only** | GPT、Claude、Llama | 单向（只能看到前文） | **生成类**：对话、续写、代码 |
| **Encoder-Decoder** | T5、BART | 编码双向 + 解码单向 | **转换类**：翻译、摘要 |

**当前大模型主流是 Decoder-only**，因为它统一了所有任务形式（都变成"续写"），且更容易 scale。

---

# 第 33 周　预训练模型与微调（12 小时）

对应知识库：`KB-NLP-004`

## 33.1 预训练-微调范式

```
第一阶段：预训练（别人做，花费百万美元）
   在海量无标注文本上训练
   BERT 用掩码语言模型：把 15% 的词遮住，让模型猜
   "机器[MASK]是人工智能的分支" → 预测 [MASK]="学习"
   学到的是通用的语言理解能力
        ↓
第二阶段：微调（你做，几十块钱或免费）
   在你的小规模标注数据上继续训练
   只需几千条数据，几十分钟
   得到专门解决你的任务的模型
```

**这个范式的价值**：把需要百万美元的能力，用几十块钱迁移到你的任务上。

## 33.2 HuggingFace 实战

```python
# pip install transformers datasets evaluate accelerate
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
                          TrainingArguments, Trainer, DataCollatorWithPadding)
from datasets import Dataset
import numpy as np
import evaluate

MODEL_NAME = "hfl/chinese-roberta-wwm-ext"   # 中文任务的常用选择
NUM_LABELS = 2

tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForSequenceClassification.from_pretrained(MODEL_NAME, num_labels=NUM_LABELS)

# ── 准备数据 ────────────────────────────────────
def tokenize_fn(batch):
    return tokenizer(batch["text"], truncation=True, max_length=256)

train_ds = Dataset.from_dict({"text": train_texts, "label": train_labels}).map(tokenize_fn, batched=True)
val_ds = Dataset.from_dict({"text": val_texts, "label": val_labels}).map(tokenize_fn, batched=True)

# ── 评估函数 ────────────────────────────────────
acc_metric = evaluate.load("accuracy")
f1_metric = evaluate.load("f1")

def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    return {
        "accuracy": acc_metric.compute(predictions=preds, references=labels)["accuracy"],
        "f1": f1_metric.compute(predictions=preds, references=labels, average="macro")["f1"],
    }

# ── 训练配置 ────────────────────────────────────
args = TrainingArguments(
    output_dir="./results",
    num_train_epochs=3,                    # 微调通常 2-4 轮就够，多了会过拟合
    per_device_train_batch_size=16,
    per_device_eval_batch_size=32,
    learning_rate=2e-5,                    # ★ 微调用很小的学习率（从头训练是 1e-3）
    warmup_ratio=0.1,                      # 前 10% 步数用来预热学习率
    weight_decay=0.01,
    eval_strategy="epoch",
    save_strategy="epoch",
    load_best_model_at_end=True,
    metric_for_best_model="f1",
    logging_steps=50,
    fp16=True,                             # 混合精度，省显存加速（需要GPU）
)

trainer = Trainer(
    model=model,
    args=args,
    train_dataset=train_ds,
    eval_dataset=val_ds,
    tokenizer=tokenizer,
    data_collator=DataCollatorWithPadding(tokenizer),
    compute_metrics=compute_metrics,
)

trainer.train()
print(trainer.evaluate())
trainer.save_model("./my-text-classifier")
```

**微调的关键超参数**：

| 参数 | 推荐值 | 说明 |
|---|---|---|
| `learning_rate` | 1e-5 ~ 5e-5 | **比从头训练小 100 倍**，太大会破坏预训练权重 |
| `num_train_epochs` | 2 ~ 4 | 太多轮会过拟合，微调不需要训很久 |
| `batch_size` | 16 / 32 | 显存不够就用梯度累积 |
| `warmup_ratio` | 0.06 ~ 0.1 | 预热能显著稳定训练 |
| `max_length` | 128 / 256 / 512 | 越长越慢（注意力是 O(L²)），按实际文本长度定 |

## 33.3 参数高效微调 PEFT / LoRA

全量微调一个 70 亿参数模型需要几十 GB 显存。**LoRA** 只训练很小的一部分新增参数：

```python
# pip install peft
from peft import LoraConfig, get_peft_model, TaskType

lora_config = LoraConfig(
    task_type=TaskType.SEQ_CLS,
    r=8,                       # 低秩矩阵的秩，越大容量越强但参数越多
    lora_alpha=32,             # 缩放系数，通常设为 r 的 2-4 倍
    lora_dropout=0.1,
    target_modules=["query", "value"],    # 对哪些层加 LoRA
)

model = get_peft_model(model, lora_config)
model.print_trainable_parameters()
# 输出类似：trainable params: 294,912 || all params: 102,563,330 || trainable%: 0.2876
```

**LoRA 的原理**：冻结原始权重 `W`，额外训练两个小矩阵 `A`（d×r）和 `B`（r×d），用 `W + BA` 作为新权重。因为 `r` 很小（8/16/32），新增参数只有原来的千分之几。

**LoRA 的实际价值**：让消费级显卡（如 24GB 的 4090）也能微调数十亿参数的模型。

## 33.4 交付物 D6：文本分类器

| 要求 | 说明 |
|---|---|
| 三级对比 | TF-IDF+LR 基线、微调小模型、（可选）LoRA 微调大模型 |
| 指标对比表 | 准确率、F1、训练时间、推理延迟、模型大小 |
| 错误分析 | 展示 20 个错分样本，归类错误原因 |
| 结论 | **在什么情况下应该选哪个方案**（这才是真正的收获） |

**报告的核心结论应该长这样**：

> "在本任务（2 分类，8000 条训练数据）上，TF-IDF+LR 的 F1 为 0.881，微调 RoBERTa 为 0.934，提升 5.3 个百分点。但推理延迟从 0.3ms 增加到 24ms（CPU），模型大小从 2MB 增加到 400MB。若业务场景是离线批量处理，推荐 RoBERTa；若是高并发在线服务且 0.88 的 F1 已满足需求，TF-IDF 方案的综合成本低一个数量级。"

---

# 第 34 周　大语言模型与提示工程（12 小时）

对应知识库：`KB-NLP-005`

## 34.1 LLM 的核心机制

**LLM 在做什么**：给定前面的所有词，预测下一个词的概率分布，然后采样一个词，重复这个过程。

```
输入: "机器学习是"
模型输出概率: {"人工": 0.31, "一": 0.18, "计算": 0.12, "让": 0.09, ...}
采样得到: "人工"
新输入: "机器学习是人工"
继续...
```

**就是这么简单。** 所有的对话、推理、写代码能力，都是从"预测下一个词"这个任务中涌现出来的。

## 34.2 关键生成参数

| 参数 | 作用 | 调大的效果 | 建议值 |
|---|---|---|---|
| `temperature` | 控制随机性 | 更有创意但更容易出错 | 事实问答 0–0.3；创意写作 0.7–1.0 |
| `top_p` | 只从累计概率前 p 的词中采样 | 候选更多样 | 0.9–0.95 |
| `top_k` | 只从概率最高的 k 个词中采样 | 候选更多样 | 40–50 |
| `max_tokens` | 最大生成长度 | 更长的回答 | 按需 |
| `frequency_penalty` | 惩罚重复词 | 减少重复 | 0–0.5 |

**实用规则：需要确定性输出（提取信息、分类、生成 JSON）时，把 temperature 设为 0。**

## 34.3 提示工程的六个核心技巧

### ① 明确角色与任务

```
❌ 差：分析这段文本
✅ 好：你是一位资深的用户研究员。请分析以下用户评论，
      提取出用户提到的产品问题，按严重程度排序。
```

### ② 结构化输出要求

```
请以 JSON 格式输出，包含以下字段：
{
  "sentiment": "positive/negative/neutral",
  "issues": ["问题1", "问题2"],
  "severity": 1-5 的整数
}
只输出 JSON，不要有其他文字。
```

### ③ 少样本示例（Few-shot）

```
把下面的句子分类为"咨询"、"投诉"或"表扬"。

输入：请问什么时候发货？
输出：咨询

输入：等了半个月还没到，太差了！
输出：投诉

输入：客服小姐姐态度特别好
输出：表扬

输入：这个东西怎么用啊
输出：
```

**Few-shot 是提升准确率最有效的手段之一**，尤其对于格式和边界判断。

### ④ 思维链（Chain-of-Thought）

```
❌ 直接问：小明有5个苹果，给了小红2个，又买了3个，现在有几个？
✅ 加一句：请一步步思考，写出推理过程，最后给出答案。
```

对于需要多步推理的任务，让模型"想清楚再答"能大幅提升准确率。

### ⑤ 提供上下文与约束

```
背景：我们是一家面向中小企业的 SaaS 公司。
约束：回答不超过 200 字；不要使用专业术语；面向非技术人员。
如果信息不足以回答，请直接说"信息不足"，不要编造。
```

**最后那句"不要编造"很关键**——它能显著降低幻觉率。

### ⑥ 拆分复杂任务

不要一个提示词让模型做 5 件事。拆成多步：

```
步骤1：从文档中提取所有涉及金额的句子
步骤2：对每个句子，识别金额数值和币种
步骤3：汇总并转换为统一币种
```

## 34.4 API 调用实践

```python
# pip install anthropic
import anthropic
import os, json

client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])

def classify_review(review_text):
    """用 LLM 做结构化信息抽取。"""
    message = client.messages.create(
        model="claude-sonnet-5",
        max_tokens=512,
        temperature=0,                       # 结构化抽取用 0，保证稳定
        system=(
            "你是一位用户评论分析专家。你的输出必须是合法的 JSON，"
            "不包含任何解释性文字或 markdown 代码块标记。"
        ),
        messages=[{
            "role": "user",
            "content": f"""分析以下用户评论，输出 JSON：
{{
  "sentiment": "positive|negative|neutral",
  "aspects": [{{"aspect": "方面名称", "opinion": "观点", "polarity": "positive|negative"}}],
  "has_complaint": true/false
}}

评论：{review_text}"""
        }],
    )
    text = message.content[0].text.strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        # 生产环境必须有容错：LLM 偶尔会输出非法 JSON
        return {"error": "解析失败", "raw": text}

result = classify_review("物流很快，但是包装太差了，盒子都压扁了")
print(json.dumps(result, ensure_ascii=False, indent=2))
```

**工程注意事项**：
- **必须处理解析失败**——LLM 输出不是 100% 可靠
- **必须设置超时和重试**——网络调用会失败
- **控制成本**——按 token 计费，长文档要先截断或摘要
- **不要把敏感数据发给第三方 API**——注意合规

## 34.5 LLM 的局限（必须清醒认识）

| 局限 | 表现 | 缓解方法 |
|---|---|---|
| **幻觉** | 一本正经地编造事实、引用不存在的文献 | RAG 提供真实依据；要求引用来源；降低 temperature |
| **知识截止** | 不知道训练之后发生的事 | 检索增强、工具调用 |
| **上下文长度限制** | 超长文档放不下 | 切分 + 检索；分层摘要 |
| **数学与精确计算弱** | 大数运算容易出错 | 让它写代码来算，而不是直接算 |
| **无法真正学习** | 对话结束就忘了 | 外部记忆、向量库 |
| **成本与延迟** | 比传统模型贵几个数量级 | 简单任务用小模型；缓存高频结果 |

---

# 第 35–36 周　RAG 系统与综合项目（24 小时）

对应知识库：`KB-NLP-006`

## 35.1 RAG 的原理与价值

**RAG（Retrieval-Augmented Generation，检索增强生成）**：先从你的知识库里检索相关内容，再让 LLM 基于这些内容回答。

```
用户提问
   │
   ▼
① 把问题转成向量（Embedding）
   │
   ▼
② 在向量数据库中检索最相关的 K 个文档片段
   │
   ▼
③ 把问题 + 检索到的片段一起放进提示词
   │
   ▼
④ LLM 基于给定材料生成答案（并标注来源）
```

**RAG 解决了三个核心问题**：
1. **幻觉** —— 答案有据可查
2. **知识更新** —— 更新文档即可，无需重新训练模型
3. **私有数据** —— 用你自己的文档，模型没见过也能回答

## 35.2 完整 RAG 实现

```python
# pip install sentence-transformers faiss-cpu anthropic
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import anthropic
import os
import re


class SimpleRAG:
    """一个可运行的最小 RAG 系统。"""

    def __init__(self, embed_model="BAAI/bge-small-zh-v1.5", llm_model="claude-sonnet-5"):
        self.encoder = SentenceTransformer(embed_model)
        self.client = anthropic.Anthropic(api_key=os.environ["ANTHROPIC_API_KEY"])
        self.llm_model = llm_model
        self.index = None
        self.chunks = []
        self.metadata = []

    # ── 第①步：文档切分 ──────────────────────────────
    def chunk_document(self, text, chunk_size=500, overlap=100, source="unknown"):
        """按句子边界切分，带重叠。

        为什么要重叠：防止关键信息刚好被切在两块之间。
        为什么按句子切：避免把一句话拦腰截断，破坏语义。
        """
        sentences = re.split(r"(?<=[。！？\n])", text)
        sentences = [s.strip() for s in sentences if s.strip()]

        chunks, current, current_len = [], [], 0
        for sent in sentences:
            if current_len + len(sent) > chunk_size and current:
                chunks.append("".join(current))
                # 保留末尾部分作为重叠
                keep, keep_len = [], 0
                for s in reversed(current):
                    if keep_len + len(s) > overlap:
                        break
                    keep.insert(0, s); keep_len += len(s)
                current, current_len = keep, keep_len
            current.append(sent); current_len += len(sent)
        if current:
            chunks.append("".join(current))

        for i, c in enumerate(chunks):
            self.chunks.append(c)
            self.metadata.append({"source": source, "chunk_id": i})
        return chunks

    # ── 第②步：建立向量索引 ──────────────────────────
    def build_index(self, batch_size=32):
        embeddings = self.encoder.encode(
            self.chunks, batch_size=batch_size,
            show_progress_bar=True, normalize_embeddings=True   # 归一化后内积=余弦相似度
        )
        dim = embeddings.shape[1]
        self.index = faiss.IndexFlatIP(dim)                     # IP = 内积
        self.index.add(embeddings.astype("float32"))
        print(f"索引建立完成：{len(self.chunks)} 个片段，维度 {dim}")

    # ── 第③步：检索 ──────────────────────────────────
    def retrieve(self, query, top_k=5, score_threshold=0.3):
        q_emb = self.encoder.encode([query], normalize_embeddings=True).astype("float32")
        scores, indices = self.index.search(q_emb, top_k)
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx >= 0 and score >= score_threshold:
                results.append({
                    "text": self.chunks[idx],
                    "score": float(score),
                    "meta": self.metadata[idx],
                })
        return results

    # ── 第④步：生成答案 ──────────────────────────────
    def answer(self, question, top_k=5):
        docs = self.retrieve(question, top_k=top_k)
        if not docs:
            return {"answer": "知识库中没有找到相关信息。", "sources": []}

        context = "\n\n".join(
            f"[片段{i+1} | 来源:{d['meta']['source']} | 相似度:{d['score']:.3f}]\n{d['text']}"
            for i, d in enumerate(docs)
        )

        prompt = f"""请严格根据下面提供的参考资料回答问题。

要求：
1. 只使用参考资料中的信息，不要使用你自己的知识
2. 如果参考资料不足以回答，明确说"根据现有资料无法回答"
3. 在答案中标注信息来自哪个片段，格式如 [片段1]
4. 不要编造任何参考资料中没有的内容

参考资料：
{context}

问题：{question}

答案："""

        msg = self.client.messages.create(
            model=self.llm_model,
            max_tokens=1024,
            temperature=0,
            messages=[{"role": "user", "content": prompt}],
        )
        return {"answer": msg.content[0].text, "sources": docs}


# ── 使用示例 ────────────────────────────────────────
rag = SimpleRAG()
with open("my_docs.txt", encoding="utf-8") as f:
    rag.chunk_document(f.read(), source="产品手册")
rag.build_index()

result = rag.answer("这个产品的退货政策是什么？")
print(result["answer"])
print("\n参考来源：")
for s in result["sources"]:
    print(f"  [{s['score']:.3f}] {s['text'][:80]}...")
```

## 35.3 RAG 效果优化清单

RAG 系统效果不好时，**按这个顺序排查**：

| 优先级 | 环节 | 优化手段 |
|---|---|---|
| 1 | **切分策略** | 调整 chunk_size（300–800）；按语义/标题结构切分；增加重叠 |
| 2 | **Embedding 模型** | 中文用 `bge-*-zh`、`m3e`、`text2vec`；试几个对比效果 |
| 3 | **检索召回** | 混合检索（向量 + BM25 关键词）；提高 top_k |
| 4 | **重排 Rerank** | 用 Cross-Encoder 对召回的 20 条重新排序，取 Top 5 |
| 5 | **查询改写** | 用 LLM 把用户口语化的问题改写成检索友好的形式 |
| 6 | **提示词** | 强调"只用给定材料"；要求标注来源 |
| 7 | **元数据过滤** | 按时间、部门、文档类型先过滤再检索 |

**混合检索特别重要**：向量检索擅长语义匹配但对精确的专有名词、编号、型号不敏感。BM25 关键词检索恰好互补。二者结合（如 RRF 融合）通常比单一方法提升 10–20%。

## 35.4 RAG 效果评估

不能只靠"感觉还行"。要建立评估集：

| 维度 | 指标 | 怎么测 |
|---|---|---|
| **检索质量** | Recall@K、MRR | 人工标注 50–100 个问题的正确文档，看是否被召回 |
| **答案准确性** | 人工评分 / LLM 评分 | 1–5 分，或直接判断"正确/部分正确/错误" |
| **忠实度** | 是否有幻觉 | 检查答案中的每个事实是否能在检索片段中找到 |
| **拒答能力** | 无关问题的拒答率 | 故意问知识库外的问题，看是否正确拒答 |

**准备一个 50 题的评估集是 RAG 项目的最低要求。** 没有评估集，你无法判断任何改动是变好还是变差。

## 36.1 综合项目 D7：RAG 问答系统

### 项目要求

| 模块 | 必须实现 | 加分项 |
|---|---|---|
| 文档处理 | 至少支持 txt/md；切分策略可配置 | 支持 PDF/Word；按标题层级切分 |
| 向量化 | 用开源 embedding 模型 | 对比 2 个以上模型的效果 |
| 检索 | 向量检索 + 相似度阈值 | 混合检索 + Rerank |
| 生成 | 基于检索结果生成，标注来源 | 流式输出、多轮对话 |
| 评估 | **50 题评估集 + 量化结果** | 自动化评估脚本 |
| 界面 | 命令行即可 | Gradio/Streamlit 网页界面 |

### 报告必须包含

1. 系统架构图与各模块说明
2. 关键设计决策及理由（为什么选这个 chunk_size？为什么用这个 embedding 模型？）
3. **评估集构建方法与评估结果**
4. **至少 3 次优化迭代的量化对比**（如：加了 Rerank，Recall@5 从 0.72 提升到 0.86）
5. 失败案例分析（哪类问题回答不好？为什么？）
6. 成本估算（每次问答的 token 消耗与费用）
7. 局限与下一步计划

## 36.2 全程复盘与下一步规划

### 36 周回顾清单

请逐项回答，写成一份文档：

1. 我完成了哪些交付物？质量如何？
2. 哪个阶段学得最扎实？哪个最薄弱？
3. 我踩过最大的坑是什么？怎么避免再犯？
4. 我最感兴趣的方向是什么？
5. 我的作品集能证明什么能力？还缺什么？

### 三条进阶路径

| 路径 | 适合谁 | 下一步学什么 |
|---|---|---|
| **算法工程师** | 喜欢建模和实验 | 读经典论文、复现方法、深入某个垂直领域（CV/NLP/推荐） |
| **机器学习工程师 MLE** | 喜欢工程和系统 | Docker/K8s、模型服务化、特征平台、MLOps 全链路、性能优化 |
| **数据科学家** | 喜欢业务和分析 | 因果推断、A/B 实验设计、业务指标体系、SQL 深化、可视化叙事 |

### 持续学习的四个来源

| 来源 | 具体建议 | 频率 |
|---|---|---|
| **论文** | arXiv 的 cs.CL / cs.LG；Papers with Code 看有代码的 | 每周 1–2 篇 |
| **代码** | 读优秀开源项目源码（transformers、scikit-learn） | 每月 1 个模块 |
| **竞赛** | Kaggle、天池 | 每季度 1 次 |
| **实践** | 把学到的用在工作或个人项目上 | 持续 |

**最后一条最重要。** 不用起来的知识会在 3 个月内忘光。找一个真实的问题持续做下去，比读 100 篇论文更有价值。

---

# 阶段五总检查清单

## NLP 基础

- [ ] 能说出 6 类 NLP 任务及其输入输出
- [ ] 知道不同任务该做哪些文本清洗、不该做哪些
- [ ] 会用 jieba 分词并添加领域词典
- [ ] 理解子词切分（BPE/WordPiece）解决了什么问题

## 文本表示

- [ ] 理解 TF-IDF 的原理和计算
- [ ] 能用 TF-IDF + LR 快速建立强基线
- [ ] 理解词向量的分布假说
- [ ] 会训练和使用 Word2Vec
- [ ] **能说出静态词向量的根本局限**

## Transformer

- [ ] 能解释为什么需要注意力机制
- [ ] 理解 Q/K/V 的含义和注意力公式的四个步骤
- [ ] 知道为什么要除以 √d_k
- [ ] 理解多头注意力的作用
- [ ] 知道残差连接、层归一化、前馈网络各自的作用
- [ ] 理解位置编码的必要性
- [ ] 能区分 Encoder-only / Decoder-only / Encoder-Decoder 的适用场景

## 预训练与微调

- [ ] 理解预训练-微调范式的价值
- [ ] 会用 HuggingFace Trainer 微调模型
- [ ] 知道微调的学习率要比从头训练小 100 倍
- [ ] 理解 LoRA 的原理和价值

## 大模型应用

- [ ] 理解 LLM 的自回归生成机制
- [ ] 掌握 temperature/top_p 等参数的作用
- [ ] 掌握 6 个提示工程技巧
- [ ] **能清醒地列举 LLM 的 6 个局限**
- [ ] 会调用 API 并做好容错处理

## RAG

- [ ] 理解 RAG 解决的三个问题
- [ ] 能实现完整的切分→索引→检索→生成链路
- [ ] 掌握 7 项优化手段及优先级
- [ ] **会构建评估集并量化评估效果**

## 交付物

- [ ] **D6：文本分类器（三方案对比 + 选型结论）**
- [ ] **D7：RAG 问答系统（50 题评估集 + 3 次量化迭代）**
- [ ] **全程复盘文档 + 下一步规划**

---

# 结语

36 周走完，你从一个零基础学习者，变成了：

- 能独立完成端到端机器学习项目的人
- 理解算法原理而不只是调库的人
- 能训练和调试神经网络的人
- 在 NLP 方向有实战能力的人
- **手上有 7 个交付物作为能力证明的人**

更重要的是，你建立了一套**可迁移的学习方法**：先跑通再深究、用问题驱动理论、每个阶段都有产出物、系统化地做误差分析和消融实验。

机器学习领域每年都在变，但这套方法不会过时。

**下一步**：请阅读《06-学习方法论与资源清单》巩固方法，并用《07-阶段任务分工与能力检查清单》做一次完整自评。
