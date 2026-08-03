---
id: KB-DL-001
title: 神经网络与前向传播
category: 深度学习
subcategory: 网络基础
tags: [神经网络, 前向传播, MLP, 全连接层, 权重初始化, 归纳偏置]
difficulty: 中级
prerequisites: [KB-MATH-001, KB-ALGO-002]
related: [KB-DL-002, KB-DL-003, KB-DL-004, KB-CORE-004]
applicable_tasks: [二分类, 多分类, 回归]
data_types: [结构化表格, 图像, 文本]
api: torch.nn.Linear
updated: 2026-08-02
---

# 神经网络与前向传播

## 一句话定义

神经网络把大量"加权求和 + 非线性激活"的单元分层堆叠，通过前向传播把输入逐层变换成输出，其表达能力来自激活函数引入的非线性。

## 核心原理

### 单个神经元 = 逻辑回归

```
x₁ ──w₁──┐
x₂ ──w₂──┼──→ z = Σwᵢxᵢ + b ──→ a = f(z) ──→ 输出
x₃ ──w₃──┘      (线性部分)      (激活函数)
```

配 Sigmoid 激活时，一个神经元就是逻辑回归（见 KB-ALGO-002）。神经网络的全部威力来自**分层堆叠 + 非线性**。

### 为什么必须有激活函数

若没有激活函数，多层线性变换叠加仍是线性变换：

```
第1层: h = W₁x + b₁
第2层: y = W₂h + b₂ = W₂(W₁x + b₁) + b₂ = (W₂W₁)x + (W₂b₁ + b₂)
```

等价于单层线性模型。**堆一百层也没用。** 激活函数是深层网络能表达复杂函数的唯一原因（见 KB-DL-003）。

### 前向传播的形状变换

```python
X    (batch, d_in)
  │  @ W1 (d_in, h1) + b1 (h1,)
h1   (batch, h1)  → 激活
  │  @ W2 (h1, h2) + b2
h2   (batch, h2)  → 激活
  │  @ W3 (h2, d_out) + b3
out  (batch, d_out)
```

**形状对齐是深度学习报错率最高的地方**。养成在每行注释里标注形状变化的习惯。

### 通用逼近定理及其局限

理论结论：**只有一个隐藏层的网络，只要神经元足够多，就能以任意精度逼近任何连续函数。**

**但这个定理不能作为架构设计依据**，因为它：
- 不说需要多少神经元（可能指数级）
- 不说能否通过训练**找到**这组参数
- 不保证泛化能力

**实践共识：深而窄的网络通常优于浅而宽的网络**——深度带来的层次化特征表示更有效。

### 输出层设计

| 任务 | 输出维度 | 激活 | 损失函数 |
|---|---|---|---|
| 回归 | 1 | **无** | MSE / Huber |
| 多输出回归 | k | 无 | MSE |
| 二分类 | 1 | Sigmoid | BCEWithLogitsLoss |
| 多分类（互斥） | K | Softmax | CrossEntropyLoss |
| 多标签分类 | K | **Sigmoid** | BCEWithLogitsLoss |

**PyTorch 的重要约定**：`CrossEntropyLoss` 与 `BCEWithLogitsLoss` **内部已包含 Softmax/Sigmoid**，输出层不要再加激活，直接传 logits。重复加会导致梯度错误（见 KB-CORE-003）。

### 权重初始化

不能全初始化为 0——所有神经元梯度相同，会学到完全一样的东西（**对称性问题**）；也不能太大或太小，否则激活值逐层放大或衰减。

| 方法 | 方差 | 配套激活 |
|---|---|---|
| **He / Kaiming** | `2 / fan_in` | **ReLU 系列** |
| **Xavier / Glorot** | `2 / (fan_in + fan_out)` | Sigmoid / Tanh |
| 正交初始化 | — | RNN |
| 零初始化 | — | **仅用于偏置 b** |

PyTorch 的 `nn.Linear` 默认已用合理的初始化（Kaiming uniform 的变体），一般无需手动设置。

### 网络容量的估算

```
全连接层参数量 = d_in × d_out + d_out
```

**经验参考**：参数量与训练样本数的比例是过拟合风险的粗略指标。参数量远超样本数时需要强正则（但见 KB-CORE-002 的双下降现象——这个直觉对超大模型不成立）。

### 结构化数据上的定位

| | 神经网络 | GBDT |
|---|---|---|
| 表格数据精度 | 通常较低 | **通常更高** |
| 训练速度 | 慢 | **快** |
| 调参难度 | 高 | 中 |
| 需要标准化 | **是** | 否 |
| 缺失值 | 需处理 | **原生支持** |

**结论：结构化表格数据优先用 GBDT，不要用神经网络。** 神经网络的主场是图像、文本、语音等非结构化数据。

## 数学表述

| 符号 | 含义 |
|---|---|
| `x ∈ ℝ^{d_in}` | 输入向量 |
| `W^{(l)} ∈ ℝ^{d_{l-1} × d_l}` | 第 l 层权重 |
| `b^{(l)}` | 第 l 层偏置 |
| `z^{(l)}` | 第 l 层线性输出（pre-activation） |
| `a^{(l)}` | 第 l 层激活输出 |
| `f` | 激活函数 |

**前向传播**：

```
a^{(0)} = x
z^{(l)} = a^{(l-1)} W^{(l)} + b^{(l)}
a^{(l)} = f( z^{(l)} )
ŷ = a^{(L)}
```

**He 初始化**：`W ~ N(0, 2/d_in)`
**Xavier 初始化**：`W ~ N(0, 2/(d_in + d_out))`

## 关键参数

| 参数 | 作用 | 调大 | 调小 | 推荐值 |
|---|---|---|---|---|
| 隐藏层数 | 深度 | 表达力↑，训练难度↑ | 欠拟合 | 表格 2–4；图像/文本用成熟架构 |
| 每层宽度 | 单层容量 | 参数量↑，易过拟合 | 欠拟合 | 64–512；常见做法逐层减半 |
| `batch_size` | 每步样本数 | 梯度稳但需更大 lr | 噪声大 | 32–256 |
| 激活函数 | 非线性形式 | — | — | 隐藏层 ReLU/GELU |
| 初始化 | 初始权重分布 | — | — | ReLU 用 He；框架默认通常够用 |
| `dropout` | 随机失活率 | 更强正则 | 效果弱 | 0.1–0.5 |

## 适用条件

- **图像、文本、语音、视频等非结构化数据**
- 数据量大（通常 ≥ 数万条）
- 存在复杂的层次化模式
- 需要端到端学习特征表示（避免手工特征工程）
- 需要迁移学习（利用预训练模型）

## 不适用条件

- **结构化表格数据** → GBDT 通常更好、更快、更易调
- **小数据集**（< 几千条）→ 极易过拟合；用简单模型或迁移学习
- **需要强可解释性** → 黑盒；SHAP 等工具解释成本高
- **计算资源受限** → 训练需 GPU
- **需要严格的推理延迟保证** → 大模型推理慢
- **特征间无空间/时序/语义结构** → 神经网络的归纳偏置发挥不出来

## 常见误区

| 误区 | 为什么错 | 正确做法 |
|---|---|---|
| 表格数据首选神经网络 | GBDT 通常更好 | 先试 LightGBM |
| 输出层加 Softmax 又用 CrossEntropyLoss | 重复计算，梯度错误 | 直接输出 logits |
| 权重全初始化为 0 | 对称性问题，所有神经元学到相同东西 | 用 He/Xavier；框架默认即可 |
| 不标准化输入 | 收敛极慢或不收敛 | 输入必须标准化 |
| 网络越深越好 | 深度带来梯度传播与优化困难 | 加残差连接；或用成熟架构 |
| 用通用逼近定理证明单层够用 | 定理不谈神经元数量与可学习性 | 深而窄通常优于浅而宽 |
| 多标签分类用 Softmax | Softmax 强制类别互斥 | 用 Sigmoid + BCE |
| 回归任务输出层加 ReLU | 限制输出为非负 | 回归输出层不加激活 |

## 最小代码模板

```python
import numpy as np
import torch
import torch.nn as nn

# ══ 纯 NumPy 实现前向传播：理解每一步 ══════
def relu(x): return np.maximum(0, x)

def softmax(x):
    e = np.exp(x - x.max(axis=1, keepdims=True))   # ★ 减最大值防溢出
    return e / e.sum(axis=1, keepdims=True)

class NumpyMLP:
    def __init__(self, dims, seed=42):
        """dims 如 [784, 256, 128, 10]"""
        rng = np.random.default_rng(seed)
        self.W, self.b = [], []
        for i in range(len(dims) - 1):
            # He 初始化：方差 2/fan_in，适配 ReLU
            self.W.append(rng.normal(0, np.sqrt(2.0 / dims[i]), (dims[i], dims[i+1])))
            self.b.append(np.zeros(dims[i+1]))

    def forward(self, X, verbose=False):
        a = X
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            z = a @ W + b
            a = softmax(z) if i == len(self.W) - 1 else relu(z)
            if verbose:
                print(f"  层{i+1}: {tuple(z.shape)}  参数量 {W.size + b.size:,}")
        return a

net = NumpyMLP([784, 256, 128, 10])
out = net.forward(np.random.randn(32, 784), verbose=True)
print(f"输出形状 {out.shape}，每行概率和 {out.sum(1)[:3]}")

# ══ PyTorch 标准写法 ═══════════════════════
class MLP(nn.Module):
    def __init__(self, in_dim, hidden=(256, 128), out_dim=10,
                 dropout=0.2, use_bn=True):
        super().__init__()
        layers, prev = [], in_dim
        for h in hidden:
            layers.append(nn.Linear(prev, h))
            if use_bn:
                layers.append(nn.BatchNorm1d(h))
            layers.append(nn.ReLU())
            if dropout > 0:
                layers.append(nn.Dropout(dropout))
            prev = h
        layers.append(nn.Linear(prev, out_dim))    # ★ 输出层不加激活
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)                          # 返回 logits

model = MLP(784, (256, 128), 10)
n_params = sum(p.numel() for p in model.parameters())
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"\n总参数 {n_params:,} | 可训练 {n_train:,}")

# ══ 输出层与损失的正确配对 ═════════════════
TASK_CONFIG = {
    "回归":      dict(out_dim=1, activation=None,      loss="nn.MSELoss()"),
    "二分类":    dict(out_dim=1, activation=None,      loss="nn.BCEWithLogitsLoss()"),
    "多分类":    dict(out_dim="K", activation=None,    loss="nn.CrossEntropyLoss()"),
    "多标签":    dict(out_dim="K", activation=None,    loss="nn.BCEWithLogitsLoss()"),
}
for task, cfg in TASK_CONFIG.items():
    print(f"{task:8s} 输出维度={str(cfg['out_dim']):3s} "
          f"输出层激活={str(cfg['activation']):5s} 损失={cfg['loss']}")
# 注意：全部"输出层激活=None"，因为损失函数内部已包含

# ══ 形状调试：最常见的报错来源 ═════════════
def trace_shapes(model, input_shape):
    """逐层打印形状，定位维度不匹配。"""
    x = torch.randn(*input_shape)
    print(f"输入 {tuple(x.shape)}")
    for name, layer in model.named_children():
        if isinstance(layer, nn.Sequential):
            for i, sub in enumerate(layer):
                x = sub(x)
                print(f"  {name}[{i}] {sub.__class__.__name__:15s} → {tuple(x.shape)}")
        else:
            x = layer(x)
            print(f"  {name} {layer.__class__.__name__:15s} → {tuple(x.shape)}")
    return x

model.eval()
with torch.no_grad():
    trace_shapes(model, (4, 784))

# ══ 手动初始化（需要时）═══════════════════
def init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")   # He，配 ReLU
        if m.bias is not None:
            nn.init.zeros_(m.bias)                                # 偏置可以为 0
model.apply(init_weights)
```

## 关联知识

| 关系 | 条目 | 说明 |
|---|---|---|
| 前置 | KB-MATH-001 | 每层都是矩阵乘法 |
| 前置 | KB-ALGO-002 | 单个神经元即逻辑回归 |
| 后继 | KB-DL-002 | 前向传播的反向即反向传播 |
| 相关 | KB-DL-003 | 激活函数决定非线性形式 |
| 相关 | KB-DL-004 | 训练技巧与正则化 |
| 对比 | KB-ALGO-008 | 表格数据上 GBDT 通常更优 |

## 检索关键词

神经网络, neural network, 前向传播, forward propagation, 多层感知机, MLP, 全连接层, fully connected, dense layer, nn.Linear, 神经元, neuron, 隐藏层, hidden layer, 权重初始化, weight initialization, He初始化, Kaiming, Xavier, Glorot, 通用逼近定理, universal approximation, logits, 输出层, 参数量, 形状不匹配, shape mismatch
