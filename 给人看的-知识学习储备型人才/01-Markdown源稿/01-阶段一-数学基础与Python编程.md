---
title: "阶段一：数学基础与 Python 编程（第 1–6 周）"
subtitle: "《知识学习储备型人才》系列 · 第 01 册"
author: "学习规划文档"
date: "2026-08"
lang: zh-CN
---

# 阶段总览

| 项目 | 内容 |
|---|---|
| **周次** | 第 0 周（准备） + 第 1–6 周 |
| **总时长** | 约 84 小时（每周 12 小时 × 7 周） |
| **前置要求** | 无。会用电脑、有耐心即可 |
| **核心目标** | 能独立用 Python 完成"读数据 → 清洗 → 分析 → 可视化"全流程；对 ML 用到的数学概念建立直觉 |
| **能力等级** | L0 → L1（会用工具） |
| **交付物** | D1：一份完整的数据分析报告（含 8 张以上图表与文字结论） |
| **对应知识库** | `KB-MATH-001` ~ `KB-MATH-005`、`KB-ENG-001` |

## 本阶段的设计逻辑

很多规划把"数学"放在最前面并要求学完再往下，这是零基础学习者放弃率最高的地方。本阶段做了两个关键调整：

1. **第 2 周就跑通第一个模型**。在你还没学任何数学之前，先让你看到机器学习"能出结果"，建立正反馈。
2. **数学放在第 5–6 周，且全部用 NumPy 代码验证**。每讲一个概念，立刻用代码算一遍，把抽象符号变成可以打印出来的数字。

工具能力（Python/Pandas/可视化）占本阶段 60% 时间，数学直觉占 40%。

---

# 第 0 周　环境准备（约 4–6 小时）

## 学习目标

- 装好一套稳定的 Python 数据科学环境
- 会用 Jupyter Notebook 写和运行代码
- 会用 Git 保存自己的学习记录

## 任务 0.1　安装 Python 环境

**推荐方案：Miniconda + conda 环境隔离**

为什么不直接装 Python？因为数据科学库之间依赖复杂，conda 能帮你隔离不同项目的环境，避免"装了新库把旧项目搞崩"。

```bash
# 1. 下载并安装 Miniconda（官网选择对应操作系统版本）
#    https://docs.conda.io/en/latest/miniconda.html

# 2. 创建一个专门用于学习的环境，指定 Python 版本
conda create -n ml-learn python=3.11 -y

# 3. 激活环境（每次开始学习前都要执行）
conda activate ml-learn

# 4. 安装本阶段需要的核心库
pip install numpy pandas matplotlib seaborn scikit-learn jupyter

# 5. 验证安装
python -c "import numpy, pandas, sklearn; print('环境就绪')"
```

**验收标准**：终端输出 `环境就绪`，无报错。

## 任务 0.2　跑通 Jupyter Notebook

```bash
conda activate ml-learn
jupyter notebook
```

浏览器会自动打开。新建一个 Notebook，在第一个单元格输入并按 `Shift + Enter` 运行：

```python
print("Hello, Machine Learning!")
import numpy as np
print(np.array([1, 2, 3]) * 2)
```

**Jupyter 必会的 5 个操作**：

| 操作 | 快捷键 | 说明 |
|---|---|---|
| 运行当前单元格并跳到下一个 | `Shift + Enter` | 最常用 |
| 运行当前单元格并停留 | `Ctrl + Enter` | 反复调试时用 |
| 在下方插入新单元格 | 按 `Esc` 后按 `B` | B = below |
| 删除当前单元格 | 按 `Esc` 后连按两次 `D` | |
| 切换为 Markdown 单元格 | 按 `Esc` 后按 `M` | 用来写笔记 |

**重要习惯**：从第一天起，就在 Notebook 里用 Markdown 单元格写下"我在做什么、为什么这么做"。这些注释半年后就是你的复习资料。

## 任务 0.3　Git 基础（只学 6 个命令）

不需要精通 Git，但必须能保存学习记录。

```bash
# 一次性配置
git config --global user.name "你的名字"
git config --global user.email "你的邮箱"

# 在学习目录里初始化仓库
git init

# 每次完成一段学习后
git add .                          # 把改动加入暂存
git commit -m "完成第1周Python练习"  # 保存一个快照
git log --oneline                  # 查看历史记录
```

**建议**：在 GitHub 上建一个 `ml-learning-journey` 仓库，每周推送一次。36 周后这就是一份可见的成长记录。

## 第 0 周检查清单

- [ ] conda 环境 `ml-learn` 创建成功且能激活
- [ ] numpy / pandas / matplotlib / sklearn 均可正常 import
- [ ] 能启动 Jupyter 并运行代码
- [ ] 掌握 5 个 Jupyter 快捷键
- [ ] 完成第一次 git commit

---

# 第 1 周　Python 编程基础（12 小时）

## 学习目标

能读懂并写出机器学习代码中会出现的 Python 语法。**注意**：不需要学面向对象的高级特性、装饰器、元类等，那些在入门阶段用不到。

## 1.1 必须掌握的语法清单

| 主题 | 具体内容 | 在 ML 中的用途 |
|---|---|---|
| 变量与数据类型 | int, float, str, bool | 存储超参数、路径、标志位 |
| 容器类型 | list, dict, tuple, set | list 存样本，dict 存配置和结果 |
| 控制流 | if/elif/else, for, while | 遍历数据、条件筛选 |
| 函数 | def、参数、默认值、返回值 | 封装数据处理逻辑 |
| 列表推导式 | `[f(x) for x in xs if cond]` | 极高频，数据变换必用 |
| 文件读写 | open / with 语句 | 读取数据文件 |
| 异常处理 | try/except | 处理脏数据时防止程序崩溃 |
| 模块导入 | import / from...import | 每个 notebook 开头都要写 |

## 1.2 重点讲解：列表推导式

这是机器学习代码里出现频率最高的 Python 特性，必须形成肌肉记忆。

```python
# 传统写法
squares = []
for x in range(10):
    squares.append(x ** 2)

# 列表推导式（等价，但更简洁，也更"Python"）
squares = [x ** 2 for x in range(10)]

# 带条件筛选
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]

# 实际场景：把一批文本转成小写并去掉空白
texts = ["  Hello ", "WORLD  ", " Machine Learning "]
cleaned = [t.strip().lower() for t in texts]
# ['hello', 'world', 'machine learning']

# 字典推导式：统计每个词的长度
word_len = {w: len(w) for w in cleaned}
```

## 1.3 重点讲解：函数与默认参数

```python
def normalize(values, method="minmax", clip=True):
    """把一组数值归一化。

    参数:
        values: 数值列表
        method: "minmax" 缩放到 [0,1]，"zscore" 标准化为均值0方差1
        clip:   是否把超出范围的值截断
    返回:
        归一化后的列表
    """
    if method == "minmax":
        lo, hi = min(values), max(values)
        if hi == lo:                      # 防止除以 0，真实数据里很常见
            return [0.0] * len(values)
        out = [(v - lo) / (hi - lo) for v in values]
    elif method == "zscore":
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        std = var ** 0.5
        out = [(v - mean) / std if std > 0 else 0.0 for v in values]
    else:
        raise ValueError(f"不支持的 method: {method}")

    if clip:
        out = [max(0.0, min(1.0, v)) for v in out] if method == "minmax" else out
    return out

print(normalize([10, 20, 30, 40]))            # [0.0, 0.333, 0.667, 1.0]
print(normalize([10, 20, 30, 40], "zscore"))  # 均值0方差1
```

**请特别注意代码里的 `if hi == lo` 这一行**。这就是"防御性编程"——真实数据里一整列都是同一个值的情况非常常见，不处理就会报除零错误。养成这个习惯，能省下你后面无数调试时间。

## 1.4 本周练习（20 题，必做）

在 Notebook 里完成，每题写清题号和思路注释。

**基础题（1–10）**

1. 写一个函数，输入一个列表，返回其中的最大值和最小值（不用内置 max/min）。
2. 写一个函数，统计一段英文文本中每个单词出现的次数，返回字典。
3. 用列表推导式生成 1–100 中所有能被 3 或 5 整除的数。
4. 输入一个嵌套列表 `[[1,2],[3,4],[5,6]]`，把它拍平成 `[1,2,3,4,5,6]`。
5. 写一个函数判断字符串是否为回文（忽略大小写和空格）。
6. 给定一个字典 `{"a": 3, "b": 1, "c": 2}`，按值从大到小排序输出键。
7. 写一个函数，输入两个列表，返回它们的交集、并集、差集。
8. 读取一个 CSV 文件的前 5 行并打印（用内置 `open`，不用 pandas）。
9. 写一个函数，把一个列表按指定大小切成若干块（如 `[1,2,3,4,5]` 按 2 切成 `[[1,2],[3,4],[5]]`）。
10. 用 try/except 写一个安全的除法函数，除数为 0 时返回 `None` 并打印提示。

**应用题（11–20）**

11. 模拟一批学生成绩数据（用字典列表），计算平均分、及格率。
12. 找出成绩数据中的异常值（超出均值 ± 2 倍标准差）。
13. 写一个函数，把类别标签（如 `["猫","狗","猫","鸟"]`）转成数字编码。
14. 写一个函数计算两个等长列表的欧氏距离。
15. 实现一个简单的 min-max 归一化函数并验证结果范围在 [0,1]。
16. 给定预测值和真实值两个列表，计算准确率。
17. 实现"按比例随机划分训练集和测试集"的函数（用 `random.shuffle`）。
18. 统计一段文本中出现频率最高的 10 个词（需要先做小写化和标点去除）。
19. 写一个函数，输入一个列表，返回去重后仍保持原顺序的列表。
20. 把上面写过的所有工具函数整理进一个 `utils.py` 文件，并在 Notebook 中 import 使用。

**第 20 题非常重要**——它训练的是"把散落的代码整理成可复用模块"的习惯，这是从"写脚本的人"到"写工程的人"的第一步。

## 第 1 周检查清单

- [ ] 20 道练习题全部完成，代码可运行
- [ ] 能不查资料写出列表推导式
- [ ] 理解函数的参数、默认值、返回值
- [ ] 创建了自己的 `utils.py` 工具模块
- [ ] 完成一次 git commit

---

# 第 2 周　NumPy 与你的第一个模型（12 小时）

本周是整个学习旅程的关键节点：**你会在还没学任何数学的情况下，跑通第一个机器学习模型**。

## 2.1 NumPy 核心概念（6 小时）

NumPy 提供了 `ndarray`（N 维数组），它是所有数据科学库的地基。Pandas、scikit-learn、PyTorch 的底层数据结构都源于它。

### 为什么不用 Python 原生 list？

```python
import numpy as np
import time

# 原生 list：100 万个数每个乘 2
lst = list(range(1_000_000))
t0 = time.time()
result = [x * 2 for x in lst]
print(f"list 耗时: {time.time() - t0:.4f} 秒")

# NumPy 数组：同样的操作
arr = np.arange(1_000_000)
t0 = time.time()
result = arr * 2
print(f"numpy 耗时: {time.time() - t0:.4f} 秒")
```

你会看到 NumPy 快 20–50 倍。原因是 NumPy 用 C 实现且数据连续存储，可以做**向量化运算**——一条指令处理整个数组，不需要 Python 层面的循环。

**核心原则：在数据科学代码里，看到 for 循环就应该想想能不能用向量化替代。**

### 必须掌握的 NumPy 操作

```python
import numpy as np

# ── 创建数组 ──────────────────────────────
a = np.array([1, 2, 3])                 # 从列表创建
b = np.zeros((2, 3))                    # 2行3列全0
c = np.ones((2, 3))                     # 全1
d = np.arange(0, 10, 2)                 # [0 2 4 6 8]
e = np.linspace(0, 1, 5)                # [0. 0.25 0.5 0.75 1.]
f = np.random.randn(3, 4)               # 3x4 标准正态随机数

# ── 形状操作（极高频，必须熟练）──────────────
print(f.shape)                          # (3, 4) 查看形状
g = f.reshape(4, 3)                     # 改变形状，元素总数必须一致
h = f.reshape(-1)                       # -1 表示自动推断，这里拉平成 12 个元素
i = f.T                                 # 转置，变成 (4, 3)
j = f[np.newaxis, :, :]                 # 增加一个维度 -> (1, 3, 4)

# ── 索引与切片 ────────────────────────────
m = np.arange(12).reshape(3, 4)
print(m[0])          # 第 0 行
print(m[:, 1])       # 第 1 列（所有行）
print(m[0:2, 1:3])   # 第 0-1 行、第 1-2 列的子矩阵
print(m[m > 5])      # 布尔索引：所有大于5的元素，数据筛选必用

# ── 运算（逐元素）─────────────────────────
x = np.array([1, 2, 3])
y = np.array([4, 5, 6])
print(x + y)         # [5 7 9]   逐元素相加
print(x * y)         # [4 10 18] 逐元素相乘（注意不是矩阵乘法！）
print(x @ y)         # 32        点积/矩阵乘法用 @

# ── 聚合统计 ──────────────────────────────
m = np.arange(12).reshape(3, 4)
print(m.sum())            # 全部求和
print(m.sum(axis=0))      # 沿行方向求和 -> 每列的和，结果 4 个数
print(m.sum(axis=1))      # 沿列方向求和 -> 每行的和，结果 3 个数
print(m.mean(), m.std(), m.max(), m.argmax())
```

### 最容易踩坑的地方：axis 参数

初学者 90% 的困惑来自 `axis`。记住这个口诀：

> **`axis=k` 表示"沿着第 k 个维度做聚合，这个维度会消失"。**

```python
m = np.arange(12).reshape(3, 4)   # shape (3, 4)
m.sum(axis=0).shape               # (4,)  —— 第0维(长度3)消失了
m.sum(axis=1).shape               # (3,)  —— 第1维(长度4)消失了
```

对于二维表格数据（行=样本，列=特征）：
- `axis=0` → 对每一**列**（每个特征）统计，最常用
- `axis=1` → 对每一**行**（每个样本）统计

### 广播机制（Broadcasting）

不同形状的数组可以直接运算，NumPy 会自动"扩展"较小的那个。

```python
X = np.array([[1, 2, 3],
              [4, 5, 6]])        # shape (2, 3)
col_mean = X.mean(axis=0)        # shape (3,)  每列均值 [2.5, 3.5, 4.5]
X_centered = X - col_mean        # (2,3) - (3,) 自动广播 -> (2,3)
print(X_centered)
# [[-1.5 -1.5 -1.5]
#  [ 1.5  1.5  1.5]]
```

**这正是特征标准化的实现方式**。你在阶段二会反复用到。

## 2.2 跑通第一个机器学习模型（4 小时）

现在，在没有学过任何数学公式的情况下，我们训练一个能预测房价的模型。

```python
import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score

# ── 第①步：加载数据 ────────────────────────────────────
data = fetch_california_housing()
X = pd.DataFrame(data.data, columns=data.feature_names)  # 特征：8个属性
y = pd.Series(data.target, name="MedHouseVal")           # 标签：房价中位数

print("数据规模:", X.shape)      # (20640, 8) 两万多条样本，8个特征
print(X.head())
print("\n特征含义:")
for name in data.feature_names:
    print(" -", name)

# ── 第②步：划分训练集与测试集 ─────────────────────────
# 这一步至关重要：测试集必须是模型完全没见过的数据，
# 否则评估结果会骗你（相当于考试前看到了答案）
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,      # 20% 作为测试集
    random_state=42     # 固定随机种子，保证每次运行结果一致（可复现性）
)
print(f"\n训练集: {X_train.shape[0]} 条, 测试集: {X_test.shape[0]} 条")

# ── 第③步：训练模型（就 2 行）────────────────────────
model = LinearRegression()
model.fit(X_train, y_train)

# ── 第④步：预测并评估 ────────────────────────────────
y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"\n平均绝对误差 MAE: {mae:.3f}（单位：十万美元）")
print(f"决定系数 R²: {r2:.3f}（越接近1越好，0表示和瞎猜平均值一样）")

# ── 第⑤步：看看模型学到了什么 ────────────────────────
coef = pd.Series(model.coef_, index=X.columns).sort_values()
print("\n各特征的权重（正=推高房价，负=拉低房价）:")
print(coef)
```

**运行后请思考这三个问题**（把答案写在 Notebook 的 Markdown 单元格里）：

1. `MedInc`（家庭收入中位数）的权重为什么最大？这符合常识吗？
2. R² 大约是 0.58，意味着什么？模型能解释房价变化的多少？
3. 如果不做 `train_test_split`，直接在全部数据上训练和评估，结果会偏高还是偏低？为什么？

**这个小实验里已经藏着后面要学的全部核心概念**：特征、标签、训练集/测试集划分、模型拟合、评估指标、模型参数解释。现在不理解没关系，阶段二会逐一展开。

## 2.3 本周练习（2 小时）

1. 用 NumPy 创建一个 5×5 的随机矩阵，求每行的均值、每列的最大值。
2. 用广播机制实现对一个 (100, 5) 矩阵的按列标准化（减均值除标准差），并验证结果每列均值≈0、标准差≈1。
3. 不用循环，用布尔索引把一个数组中所有负数替换为 0。
4. 把第 2.2 节的房价模型改成只用 `MedInc` 一个特征，对比 R² 的变化，写出你的解释。
5. 把 `test_size` 从 0.2 改成 0.5 和 0.05，各跑一次，观察 R² 的稳定性变化，写出你的解释。

## 第 2 周检查清单

- [ ] 能解释 NumPy 比 list 快的原因
- [ ] 能不查文档写出 reshape、切片、布尔索引
- [ ] 理解 `axis=0` 与 `axis=1` 的区别
- [ ] 理解广播机制并能举一个例子
- [ ] 独立跑通房价预测模型
- [ ] 能说出为什么必须划分训练集和测试集

---

# 第 3 周　Pandas 数据处理（12 小时）

Pandas 是处理表格数据的标准工具。在真实项目里，你会有 60% 的时间在写 Pandas。

## 3.1 两个核心数据结构

| 结构 | 说明 | 类比 |
|---|---|---|
| `Series` | 一维带索引的数组 | Excel 的一列 |
| `DataFrame` | 二维表格，由多个 Series 组成 | 整张 Excel 表 |

## 3.2 必会操作速查

```python
import pandas as pd
import numpy as np

# ── 读取与查看 ────────────────────────────────────────
df = pd.read_csv("data.csv")            # 也有 read_excel / read_json / read_sql
df.head(10)                             # 前10行
df.tail()                               # 后5行
df.shape                                # (行数, 列数)
df.info()                               # 每列类型和非空数量 —— 拿到数据第一个要看的
df.describe()                           # 数值列的统计摘要 —— 第二个要看的
df.columns.tolist()                     # 列名列表
df.dtypes                               # 每列数据类型

# ── 选择数据 ──────────────────────────────────────────
df["age"]                               # 选一列 -> Series
df[["age", "income"]]                   # 选多列 -> DataFrame
df.loc[0:5, "age":"income"]             # 按标签选，闭区间
df.iloc[0:5, 0:3]                       # 按位置选，左闭右开
df[df["age"] > 30]                      # 条件筛选
df[(df["age"] > 30) & (df["income"] < 5000)]   # 多条件用 & |，每个条件要加括号

# ── 缺失值处理 ────────────────────────────────────────
df.isnull().sum()                       # 每列缺失多少 —— 必查
df.isnull().mean()                      # 每列缺失比例
df.dropna()                             # 删除有缺失的行（慎用，可能删掉大量数据）
df.fillna(0)                            # 用0填充
df["age"].fillna(df["age"].median())    # 用中位数填充（比均值抗异常值）
df["city"].fillna(df["city"].mode()[0]) # 类别列用众数填充

# ── 新增与修改列 ──────────────────────────────────────
df["income_per_age"] = df["income"] / df["age"]
df["age_group"] = pd.cut(df["age"], bins=[0, 18, 35, 60, 100],
                          labels=["少年", "青年", "中年", "老年"])
df["is_high_income"] = (df["income"] > 10000).astype(int)

# ── 分组聚合（核心中的核心）───────────────────────────
df.groupby("city")["income"].mean()                     # 各城市平均收入
df.groupby("city").agg({                                # 多列多种聚合
    "income": ["mean", "median", "count"],
    "age": "mean"
})
df.groupby(["city", "gender"])["income"].mean()         # 多级分组

# ── 排序与去重 ────────────────────────────────────────
df.sort_values("income", ascending=False).head(10)      # 收入最高的10人
df.drop_duplicates(subset=["user_id"], keep="first")    # 按用户ID去重

# ── 合并表格 ──────────────────────────────────────────
pd.merge(df1, df2, on="user_id", how="left")            # 类似 SQL 的 LEFT JOIN
pd.concat([df1, df2], axis=0)                           # 上下拼接（增加行）
pd.concat([df1, df2], axis=1)                           # 左右拼接（增加列）

# ── apply：对每行/每列应用自定义函数 ──────────────────
df["name_len"] = df["name"].apply(len)
df["level"] = df["income"].apply(lambda x: "高" if x > 10000 else "低")
```

## 3.3 一个完整的数据清洗流程示例

下面这段代码展示了拿到一份脏数据后的标准处理顺序。请理解每一步**为什么**这么做。

```python
import pandas as pd
import numpy as np

def clean_dataset(df, target_col=None):
    """标准数据清洗流程。返回清洗后的 DataFrame 和一份清洗报告。"""
    report = {}
    df = df.copy()                     # 永远不要原地修改原始数据
    report["原始形状"] = df.shape

    # ① 删除完全重复的行
    before = len(df)
    df = df.drop_duplicates()
    report["删除重复行"] = before - len(df)

    # ② 删除缺失率过高的列（阈值 50%）
    #    理由：缺失一半以上的列，填充引入的噪声通常大于它带来的信息
    missing_ratio = df.isnull().mean()
    high_missing = missing_ratio[missing_ratio > 0.5].index.tolist()
    df = df.drop(columns=high_missing)
    report["删除高缺失列"] = high_missing

    # ③ 数值列用中位数填充，类别列用众数填充
    #    理由：中位数不受极端值影响，比均值稳健
    num_cols = df.select_dtypes(include=[np.number]).columns
    cat_cols = df.select_dtypes(include=["object", "category"]).columns
    for col in num_cols:
        if df[col].isnull().any():
            df[col] = df[col].fillna(df[col].median())
    for col in cat_cols:
        if df[col].isnull().any():
            mode_vals = df[col].mode()
            fill = mode_vals[0] if len(mode_vals) > 0 else "未知"
            df[col] = df[col].fillna(fill)

    # ④ 处理数值异常值：用 IQR 方法截断（而不是删除）
    #    理由：删除会丢失样本，截断保留样本但削弱极端值影响
    for col in num_cols:
        if target_col is not None and col == target_col:
            continue                    # 不要处理标签列！
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_clipped = ((df[col] < lo) | (df[col] > hi)).sum()
        if n_clipped > 0:
            df[col] = df[col].clip(lo, hi)
            report[f"截断异常值_{col}"] = int(n_clipped)

    report["清洗后形状"] = df.shape
    return df, report
```

**请特别注意第 ④ 步里的 `if col == target_col: continue`**。绝对不能对标签列做异常值处理——那等于篡改了要预测的答案。这类"看起来无害但会毁掉整个项目"的细节，是本规划反复强调的重点。

## 3.4 本周练习

找一份真实数据集（推荐 Kaggle 的 Titanic 数据集，或 UCI Adult 收入数据集），完成：

1. 用 `info()` 和 `describe()` 输出数据概况，写出你的 5 条观察。
2. 统计每列缺失比例，画出缺失情况条形图。
3. 对每个类别列，统计各类别的数量分布。
4. 至少做 3 次分组聚合分析（例如：不同舱位的生还率、不同性别的平均年龄）。
5. 应用上面的 `clean_dataset` 函数，输出清洗报告。
6. 新增至少 2 个衍生特征（例如"家庭规模 = 兄弟姐妹数 + 父母子女数 + 1"）。

## 第 3 周检查清单

- [ ] 能区分 `loc` 和 `iloc`
- [ ] 能写出多条件筛选
- [ ] 能熟练使用 `groupby` + `agg`
- [ ] 知道处理缺失值的至少 3 种方法及各自适用场景
- [ ] 理解为什么不能对标签列做异常值处理
- [ ] 完成一份真实数据集的清洗

---

# 第 4 周　数据可视化与探索性分析（12 小时）

## 4.1 为什么可视化是必修课

一张图能在 3 秒内告诉你"这份数据有没有问题"，而看数字表格需要 30 分钟。经典的**安斯库姆四重奏（Anscombe's Quartet）**说明了这一点：四组数据的均值、方差、相关系数几乎完全相同，但画出来完全不同——一组是线性的，一组是曲线，一组有一个极端离群点。**只看统计量会得出完全错误的结论。**

## 4.2 六种必会图表及其用途

| 图表 | 什么时候用 | Matplotlib/Seaborn 代码 |
|---|---|---|
| **直方图** | 看单个数值特征的分布形状、是否偏斜 | `sns.histplot(df["age"], kde=True)` |
| **箱线图** | 看分布 + 发现异常值；对比不同组 | `sns.boxplot(x="class", y="fare", data=df)` |
| **散点图** | 看两个数值变量的关系 | `sns.scatterplot(x="age", y="income", data=df)` |
| **条形图** | 对比类别之间的数量或均值 | `sns.barplot(x="city", y="income", data=df)` |
| **热力图** | 看所有特征两两之间的相关性 | `sns.heatmap(df.corr(), annot=True, cmap="coolwarm")` |
| **折线图** | 看随时间/顺序的变化趋势 | `plt.plot(df["date"], df["sales"])` |

## 4.3 标准 EDA 流程模板

```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# 中文显示配置（Windows 用 SimHei，Mac 用 Arial Unicode MS）
plt.rcParams["font.sans-serif"] = ["SimHei", "Arial Unicode MS", "WenQuanYi Zen Hei"]
plt.rcParams["axes.unicode_minus"] = False
sns.set_style("whitegrid")

def run_eda(df, target_col):
    """标准探索性数据分析流程。"""

    # ── ① 数据概况 ────────────────────────────────
    print("=" * 50)
    print(f"样本数: {df.shape[0]}, 特征数: {df.shape[1]}")
    print(f"数值特征: {len(df.select_dtypes(include=[np.number]).columns)} 个")
    print(f"类别特征: {len(df.select_dtypes(include=['object']).columns)} 个")
    print(f"总缺失值: {df.isnull().sum().sum()}")

    # ── ② 标签分布：先看要预测的东西长什么样 ──────
    fig, axes = plt.subplots(1, 2, figsize=(13, 4))
    if df[target_col].dtype == "object" or df[target_col].nunique() < 10:
        df[target_col].value_counts().plot(kind="bar", ax=axes[0], color="steelblue")
        axes[0].set_title(f"标签 {target_col} 的类别分布")
        # 检查类别不平衡 —— 这会严重影响后面的建模策略
        ratio = df[target_col].value_counts(normalize=True)
        print(f"\n类别占比:\n{ratio}")
        if ratio.max() > 0.8:
            print("⚠ 警告：存在严重类别不平衡，建模时需特殊处理")
    else:
        sns.histplot(df[target_col], kde=True, ax=axes[0], color="steelblue")
        axes[0].set_title(f"标签 {target_col} 的分布")
        skew = df[target_col].skew()
        print(f"\n标签偏度: {skew:.2f}")
        if abs(skew) > 1:
            print("⚠ 提示：标签严重偏斜，可考虑做对数变换")

    # ── ③ 缺失值可视化 ────────────────────────────
    miss = df.isnull().mean().sort_values(ascending=False)
    miss = miss[miss > 0]
    if len(miss) > 0:
        miss.plot(kind="barh", ax=axes[1], color="indianred")
        axes[1].set_title("各列缺失比例")
    plt.tight_layout()
    plt.show()

    # ── ④ 数值特征分布 ────────────────────────────
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    if target_col in num_cols:
        num_cols.remove(target_col)
    n = len(num_cols)
    if n > 0:
        rows = (n + 2) // 3
        fig, axes = plt.subplots(rows, 3, figsize=(15, 3.2 * rows))
        axes = np.array(axes).reshape(-1)
        for i, col in enumerate(num_cols):
            sns.histplot(df[col].dropna(), kde=True, ax=axes[i])
            axes[i].set_title(col)
        for j in range(n, len(axes)):
            axes[j].axis("off")
        plt.tight_layout()
        plt.show()

    # ── ⑤ 相关性热力图：找强相关特征 ──────────────
    if len(num_cols) > 1:
        corr = df[num_cols + ([target_col] if target_col in df.select_dtypes(
            include=[np.number]).columns else [])].corr()
        plt.figure(figsize=(10, 8))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm",
                    center=0, square=True)
        plt.title("特征相关性矩阵")
        plt.tight_layout()
        plt.show()

        # 自动报告高相关特征对（可能存在多重共线性）
        pairs = []
        for i in range(len(corr.columns)):
            for j in range(i + 1, len(corr.columns)):
                if abs(corr.iloc[i, j]) > 0.8:
                    pairs.append((corr.columns[i], corr.columns[j],
                                  round(corr.iloc[i, j], 3)))
        if pairs:
            print("\n⚠ 高相关特征对（|r| > 0.8，可能冗余）:")
            for a, b, v in pairs:
                print(f"   {a} ↔ {b}: {v}")
```

## 4.4 EDA 要回答的 8 个问题

做完 EDA，你应该能回答：

1. 数据有多少样本、多少特征？够不够训练模型？
2. 标签的分布是什么样？分类问题是否类别不平衡？回归问题是否严重偏斜？
3. 哪些列有缺失？缺失是随机的还是有规律的？
4. 数值特征的分布是否正态？有没有长尾？
5. 有没有明显的异常值？它们是错误数据还是真实的极端情况？
6. 哪些特征和标签相关性最强？
7. 特征之间有没有强相关（冗余）？
8. 有没有数据泄漏的风险（某个特征"太准了"，可能包含了未来信息）？

**第 8 点是重灾区**。举例：预测用户是否会流失，如果特征里有"账户注销日期"，那模型准确率会接近 100%——因为这个特征本身就是答案的一部分。这在真实项目里非常常见，务必警惕。

## 4.5 本周练习

用第 3 周清洗好的数据集，完成一份完整 EDA，要求至少 8 张图，并为每张图写 2–3 句文字结论。

## 第 4 周检查清单

- [ ] 能说出 6 种基本图表各自的适用场景
- [ ] 会用 seaborn 画热力图并解读
- [ ] 能识别类别不平衡与分布偏斜
- [ ] 理解什么是数据泄漏并能举例
- [ ] 完成 8 张图以上的 EDA 并配文字结论

---

# 第 5 周　数学直觉①：线性代数（12 小时）

**学习方式约定**：本周每个概念都必须用 NumPy 代码验证一遍。看到公式先不要慌，先跑代码看数字。

对应知识库条目：`KB-MATH-001`

## 5.1 向量：数据的基本单位

**在机器学习里，一个样本就是一个向量。**

一套房子有 8 个属性（收入、房龄、房间数……），它就是 8 维空间中的一个点，写成向量 `[8.3, 41, 6.98, ...]`。

```python
import numpy as np

house = np.array([8.32, 41.0, 6.98, 1.02, 322.0, 2.55, 37.88, -122.23])
print("这套房子是 %d 维空间中的一个点" % len(house))
```

### 向量的三个核心运算

```python
a = np.array([3, 4])
b = np.array([1, 2])

# ① 长度（模、范数）：衡量向量的"大小"
print(np.linalg.norm(a))          # 5.0，即 sqrt(3² + 4²)

# ② 点积：衡量两个向量的"相似程度"
print(np.dot(a, b))               # 3*1 + 4*2 = 11
print(a @ b)                      # 等价写法，推荐

# ③ 余弦相似度：只看方向不看长度的相似度，取值 [-1, 1]
cos_sim = (a @ b) / (np.linalg.norm(a) * np.linalg.norm(b))
print(f"余弦相似度: {cos_sim:.3f}")
```

**点积为什么重要**：它是机器学习中最基础的运算。线性回归的预测 `预测值 = 权重向量 · 特征向量 + 偏置`，就是一次点积。神经网络的每一层，本质上也是大量点积。

**余弦相似度在哪用**：推荐系统判断两个用户口味是否相似；NLP 中判断两段文本语义是否接近（阶段五会大量使用）。

## 5.2 矩阵：一批数据

**一个数据集就是一个矩阵：每行是一个样本，每列是一个特征。**

```python
# 3 个样本，每个样本 4 个特征
X = np.array([[1, 2, 3, 4],
              [5, 6, 7, 8],
              [9, 10, 11, 12]])
print(f"形状: {X.shape}")     # (3, 4) 即 (样本数, 特征数)
```

### 矩阵乘法：必须理解的一个规则

```python
A = np.random.randn(3, 4)     # 3行4列
B = np.random.randn(4, 2)     # 4行2列
C = A @ B                     # 结果 3行2列
print(C.shape)                # (3, 2)
```

**规则**：`(m, n) @ (n, p) → (m, p)`。中间的 n 必须相等且会"消掉"。

**这是深度学习报错率最高的地方**。90% 的 shape mismatch 错误都是这个规则没对齐。养成习惯：写每一行涉及矩阵运算的代码时，在注释里标注形状变化。

```python
# 示例：一层神经网络的前向传播，注释标注每步形状
X = np.random.randn(32, 784)      # (batch=32, 输入维度=784)
W1 = np.random.randn(784, 128)    # (784, 128)
b1 = np.random.randn(128)         # (128,)
h = X @ W1 + b1                   # (32,784)@(784,128) -> (32,128), +b1广播
print(h.shape)                    # (32, 128)
```

### 矩阵乘法的实际意义：线性回归

```python
# 5 个样本，3 个特征
X = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9],
              [2, 3, 1],
              [5, 1, 4]], dtype=float)
w = np.array([0.5, -0.2, 0.3])    # 每个特征的权重
b = 1.0                           # 偏置

y_pred = X @ w + b                # 一次矩阵乘法算出全部5个样本的预测
print(y_pred)

# 验证：手动算第一个样本
manual = 1*0.5 + 2*(-0.2) + 3*0.3 + 1.0
print(f"手动计算第一个样本: {manual}, 矩阵计算: {y_pred[0]}")
```

**看到这里，你已经理解了线性回归的全部数学。** 后面要学的只是"如何找到最好的 w 和 b"。

## 5.3 其他要建立直觉的概念

| 概念 | 直觉理解 | 在 ML 中的用途 | 现在需要掌握到什么程度 |
|---|---|---|---|
| **转置** `A.T` | 行列互换 | 对齐维度 | 会用即可 |
| **单位矩阵** `np.eye(n)` | 矩阵界的"1"，乘任何矩阵不变 | 正则化公式中出现 | 知道概念 |
| **逆矩阵** `np.linalg.inv(A)` | 矩阵界的"倒数"，解线性方程组 | 线性回归的解析解 | 知道概念，会调用 |
| **特征值/特征向量** | 矩阵作用下方向不变的向量及其伸缩倍数 | PCA 降维的核心 | **暂时跳过**，第 14 周学 PCA 时再学 |
| **奇异值分解 SVD** | 把矩阵拆成三个简单矩阵的乘积 | 降维、推荐系统 | **暂时跳过** |

## 5.4 本周练习

1. 用 NumPy 计算两个向量的点积和余弦相似度，手算验证。
2. 写一个函数计算任意两个样本之间的欧氏距离，并在一个 (100, 5) 的矩阵上找出距离第 0 个样本最近的 5 个样本。（这就是 KNN 算法的核心，第 11 周会正式学）
3. 给定 `X` 形状 (100, 10) 和 `W` 形状 (10, 3)，不运行代码先写出 `X @ W` 的形状，然后验证。
4. 构造两个矩阵，使得 `A @ B` 会报错，写出报错信息并解释原因。
5. 用矩阵乘法实现一个 3 层的前向传播：输入 (16, 20) → 隐层1 (20→64) → 隐层2 (64→32) → 输出 (32→1)，每层后加 ReLU（`np.maximum(0, x)`），打印每步形状。

## 第 5 周检查清单

- [ ] 理解"样本=向量、数据集=矩阵"
- [ ] 能手算点积并解释其含义
- [ ] 牢记矩阵乘法的形状规则 `(m,n)@(n,p)→(m,p)`
- [ ] 能用矩阵乘法写出线性回归的预测过程
- [ ] 完成 5 道练习题

---

# 第 6 周　数学直觉②：概率与梯度 + 阶段总结（12 小时）

对应知识库条目：`KB-MATH-002`、`KB-MATH-003`

## 6.1 概率与统计的最小必需集（4 小时）

### 描述统计：先会看数

```python
import numpy as np
data = np.array([2, 4, 4, 4, 5, 5, 7, 9])

print("均值:", data.mean())            # 4.99 —— 受极端值影响大
print("中位数:", np.median(data))      # 4.5  —— 抗极端值，脏数据首选
print("标准差:", data.std())           # 2.0  —— 衡量数据的分散程度
print("方差:", data.var())             # 4.0  —— 标准差的平方
```

**什么时候用均值，什么时候用中位数？**
收入、房价这类有长尾的数据，用中位数更能代表"典型值"。一个亿万富翁能把一个村子的平均收入拉到很高，但中位数不变。**数据清洗时填充缺失值，默认用中位数。**

### 正态分布：最重要的分布

```python
import matplotlib.pyplot as plt
samples = np.random.normal(loc=0, scale=1, size=10000)  # 均值0，标准差1
plt.hist(samples, bins=50, density=True, alpha=0.7)
plt.title("标准正态分布")
plt.show()

# 经验法则（68-95-99.7 规则）
for k in [1, 2, 3]:
    ratio = np.mean(np.abs(samples) < k)
    print(f"落在 ±{k} 个标准差内的比例: {ratio:.1%}")
```

**这个规则的实际用途**：异常值检测。超出均值 ±3 个标准差的点，只有 0.3% 的概率是正常数据，通常判定为异常。

### 条件概率与贝叶斯公式

**条件概率** `P(A|B)`：在 B 已经发生的条件下，A 发生的概率。

**贝叶斯公式**：

```
              P(B|A) × P(A)
  P(A|B) =  ─────────────────
                  P(B)
```

用一个经典例子理解它——**医学检测悖论**：

> 某疾病发病率 0.1%。检测准确率 99%（患病者 99% 检出阳性，健康者 99% 检出阴性）。
> 现在你检测结果为阳性，请问你真的患病的概率是多少？

直觉答案是 99%。正确答案是约 **9%**。

```python
p_disease = 0.001            # 患病率 P(病)
p_pos_given_disease = 0.99   # 真阳性率 P(阳|病)
p_pos_given_healthy = 0.01   # 假阳性率 P(阳|健康)

# 全概率公式：阳性总概率
p_pos = p_pos_given_disease * p_disease + p_pos_given_healthy * (1 - p_disease)
# 贝叶斯公式
p_disease_given_pos = p_pos_given_disease * p_disease / p_pos
print(f"检测阳性时真正患病的概率: {p_disease_given_pos:.1%}")   # 9.0%
```

**为什么这么低？** 因为健康人基数太大（99.9%），即使只有 1% 误判，产生的假阳性数量也远超真阳性。

**这个例子对机器学习的启示极其重要**：当正样本极其稀少时（欺诈检测、罕见病诊断），即使模型"准确率 99%"，实际预测为正的样本里大部分也是错的。这就是为什么**准确率（Accuracy）在不平衡数据上是个骗人的指标**——第 10 周会详细展开。

## 6.2 导数与梯度：机器学习如何"学习"（4 小时）

### 导数 = 变化率

导数就是函数在某一点的"斜率"，告诉你"往哪个方向走，函数值增长最快"。

```python
def f(x):
    return x ** 2

def numerical_gradient(f, x, h=1e-5):
    """数值微分：用极限定义近似计算导数"""
    return (f(x + h) - f(x - h)) / (2 * h)

for x in [-2, -1, 0, 1, 2]:
    print(f"f({x}) = {f(x)}, 导数 = {numerical_gradient(f, x):.4f}")
# 结果验证了 f'(x) = 2x
```

### 梯度下降：一句话讲清楚

要找函数的最小值，就**沿着导数的反方向走**（因为导数指向增长最快的方向，反方向就是下降最快的方向）。

```python
def gradient_descent(f, grad_f, x_init, lr=0.1, n_steps=30):
    """梯度下降：机器学习最核心的算法，就这几行"""
    x = x_init
    history = [x]
    for i in range(n_steps):
        grad = grad_f(x)         # ① 算梯度：当前位置的坡度
        x = x - lr * grad        # ② 更新：往坡度反方向走一小步
        history.append(x)
        if i % 5 == 0:
            print(f"步骤{i:3d}: x={x:8.4f}, f(x)={f(x):8.4f}, 梯度={grad:8.4f}")
    return x, history

f = lambda x: (x - 3) ** 2 + 2       # 最小值在 x=3 处，f(3)=2
grad_f = lambda x: 2 * (x - 3)

x_final, hist = gradient_descent(f, grad_f, x_init=10.0, lr=0.1)
print(f"\n最终 x = {x_final:.6f}（真实最小值点是 3）")
```

### 学习率的影响：动手感受

```python
import matplotlib.pyplot as plt

fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, lr in zip(axes, [0.01, 0.1, 1.01]):
    _, hist = gradient_descent(f, grad_f, 10.0, lr=lr, n_steps=30)
    ax.plot([f(x) for x in hist], marker="o", markersize=3)
    ax.set_title(f"学习率 = {lr}")
    ax.set_xlabel("迭代步数"); ax.set_ylabel("损失值")
plt.tight_layout(); plt.show()
```

你会观察到三种典型现象，请务必亲自跑一遍看图：

| 学习率 | 现象 | 后果 |
|---|---|---|
| 太小（0.01） | 收敛极慢，30 步还没到底 | 训练时间浪费 |
| 合适（0.1） | 平稳快速收敛 | 理想状态 |
| 太大（1.01） | 来回震荡甚至发散 | 训练失败，损失变成 NaN |

**学习率是深度学习中最重要的超参数**。阶段四你会反复调它，现在先建立这个直觉。

## 6.3 阶段一总结项目：数据分析报告 D1（4 小时）

### 项目要求

选择一份真实数据集（推荐：Kaggle Titanic、UCI Adult、或任何你感兴趣的公开数据），产出一份完整的分析报告 Notebook。

### 报告必须包含的 7 个部分

| 部分 | 内容要求 | 评分权重 |
|---|---|---|
| ① 问题定义 | 这份数据是什么？你想回答什么问题？ | 10% |
| ② 数据概况 | 样本数、特征数、每个特征的含义、数据类型 | 10% |
| ③ 数据质量检查 | 缺失值、重复值、异常值的统计与处理方案 | 20% |
| ④ 单变量分析 | 至少 4 张图，分析标签和关键特征的分布 | 15% |
| ⑤ 多变量分析 | 至少 4 张图，分析特征之间、特征与标签的关系 | 20% |
| ⑥ 关键发现 | 用文字总结 5 条以上有价值的结论 | 20% |
| ⑦ 反思 | 数据有什么局限？如果要建模，你会怎么做？ | 5% |

### 质量标准（自查）

- [ ] 每张图都有标题、坐标轴标签
- [ ] 每张图下面都有 2–3 句文字解读（**只放图不解读 = 没完成**）
- [ ] 代码有注释，Markdown 单元格有说明
- [ ] Notebook 从头到尾重跑一遍不报错（`Kernel → Restart & Run All`）
- [ ] 结论是从数据得出的，不是凭空猜的

**最后一条最重要。** 初学者常犯的错误是写"男性生还率低是因为绅士风度"——这是猜测。正确写法是"男性生还率 18.9%，显著低于女性的 74.2%（差异 55.3 个百分点）；结合泰坦尼克号'妇女儿童优先'的历史记录，这一差异可能与救生艇分配规则有关，但本数据集不包含直接证据。"

**区分"数据显示什么"和"我猜测原因是什么"，是数据素养的第一课。**

---

# 阶段一总检查清单

达到 80% 以上再进入阶段二。

## 工程能力

- [ ] 能独立创建和管理 conda 环境
- [ ] 熟练使用 Jupyter Notebook
- [ ] 会用 Git 保存学习记录
- [ ] 能把常用函数整理成可复用的 `.py` 模块

## Python 与数据处理

- [ ] 能不查资料写出列表推导式和函数定义
- [ ] 熟练使用 NumPy 的形状操作、索引、广播、聚合
- [ ] 理解 `axis` 参数的含义
- [ ] 熟练使用 Pandas 的筛选、分组聚合、合并
- [ ] 掌握至少 3 种缺失值处理方法及其适用场景
- [ ] 能识别并处理异常值

## 可视化与分析

- [ ] 会画 6 种基本图表并选对场景
- [ ] 能独立完成一份 EDA 并写出文字结论
- [ ] 能识别类别不平衡、分布偏斜、数据泄漏

## 数学直觉

- [ ] 理解向量、矩阵在 ML 中代表什么
- [ ] 能手算点积，知道余弦相似度的用途
- [ ] 牢记矩阵乘法形状规则
- [ ] 理解均值/中位数/标准差及各自适用场景
- [ ] 能用贝叶斯公式解释医学检测悖论
- [ ] 理解梯度下降的原理和学习率的影响

## 交付物

- [ ] **D1：数据分析报告已完成，包含 8 张以上图表和文字结论**

---

**下一步**：进入《02-阶段二：机器学习核心算法（第 7–14 周）》。从这里开始，你会真正理解模型是怎么"学"的。
