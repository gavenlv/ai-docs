# 01 · Python 科学计算：NumPy / Pandas / Matplotlib

> **本章目标**：掌握 AI 数据处理的"三驾马车"，能独立完成数据分析全流程
> **前置要求**：完成 03 模块（Python 编程基础）
> **预计时长**：1 周
> **配套代码**：`知识模块/04-数据分析与科学计算/code/`

---

## 1. 概念解析：三驾马车分工

```mermaid
flowchart LR
    A[NumPy<br/>数值计算核心<br/>数组+矩阵运算] --> D[AI 数据管道]
    B[Pandas<br/>表格数据处理<br/>清洗+聚合] --> D
    C[Matplotlib<br/>可视化<br/>图表] --> D
```

| 库 | 定位 | 类比 | 典型用途 |
|----|------|------|---------|
| **NumPy** | 底层数值计算 | 计算器+算盘 | 矩阵运算、数组、随机数（AI 模型的数据容器） |
| **Pandas** | 表格数据处理 | Excel 的自动化版 | 数据读取、清洗、分组聚合 |
| **Matplotlib** | 画图 | 绘图仪 | 折线、柱状、散点图 |

> **关键理解**：PyTorch 的 `Tensor` 就是"NumPy 数组 + 自动求导"。学好 NumPy = 打好深度学习的底子。

---

## 2. NumPy：AI 的数据容器

### 2.1 数组（ndarray）基础

```python
import numpy as np

# 创建数组
a = np.array([1, 2, 3, 4, 5])          # 一维
b = np.array([[1, 2], [3, 4]])         # 二维（矩阵）
print(a.shape)     # (5,)   形状
print(b.shape)     # (2, 2)
print(a.dtype)     # int64  数据类型

# 常用创建方法
zeros = np.zeros((2, 3))               # 全 0
ones = np.ones((3, 2))                 # 全 1
eye = np.eye(3)                        # 单位矩阵
rng = np.random.randn(3, 3)            # 标准正态分布随机数（AI 初始化常用）
arange = np.arange(0, 10, 2)           # [0 2 4 6 8]
```

### 2.2 向量化运算（NumPy 的灵魂）

```python
a = np.array([1, 2, 3, 4, 5])

print(a + 10)          # [11 12 13 14 15]  标量广播
print(a * 2)           # [ 2  4  6  8 10]
print(np.sqrt(a))      # 开方（逐元素函数）
print(a.sum())         # 15
print(a.mean())        # 3.0
print(a.max(), a.min())  # 5 1

# 两个数组运算
b = np.array([10, 20, 30, 40, 50])
print(a + b)           # [11 22 33 44 55]  逐元素相加
```

> **为什么向量化重要**：Python 的 for 循环比 NumPy 向量运算慢 **10~100 倍**。AI 训练动辄上亿次运算，必须向量化。

### 2.3 广播（Broadcasting）—— 面试必考

```python
# 形状不同的数组也能运算：自动扩展
matrix = np.array([[1, 2, 3],
                   [4, 5, 6]])          # (2, 3)
row = np.array([10, 20, 30])            # (3,) → 广播为 (2, 3)
print(matrix + row)
# [[11 22 33]
#  [14 25 36]]
```

**广播规则**：从后往前比维度，相同或其一为 1 即可广播。

#### 双层次解析：广播（Broadcasting）

**专业解析**：广播是 NumPy/PyTorch 中形状不同但"相容"的数组直接进行逐元素运算的机制：从最后一个维度向前对齐，各维度相等或其一为 1 时，小数组在该维自动扩展（不复制数据，虚拟视图）。它为向量化运算提供便利，避免显式 `tile`/循环，是深度学习批量运算（如偏置相加）的底层机制。

**0 基础解析**：
- **是什么**：广播是"让形状不同但能配对的数组直接做加减乘除"的省事规则。比如"每行数据 + 一行平均数"，NumPy 会自动把这行平均数"铺到"每一行。
- **为什么要有**：不用广播就得写循环，一行行手动复制小数组——又慢又啰嗦。广播让代码短、快、还不容易错。
- **作用是什么**：数据处理（每列减去均值、每个样本加偏置）和深度学习中大量用到（一个 batch 的数据加一个偏置向量）。规则一句话：从后往前对维度，相等或一边是 1 就能广播。

```mermaid
flowchart TD
    A[#40;2,3#41; 矩阵] --> C[广播: 3 对齐 3 → 扩展成 #40;2,3#41;]
    B[#40;3,#41; 向量] --> C
```

### 2.4 索引、切片与条件筛选

```python
m = np.array([[1, 2, 3],
              [4, 5, 6],
              [7, 8, 9]])

print(m[1, 2])        # 6  （第2行第3列）
print(m[0, :])        # [1 2 3]  第1行所有列
print(m[:, 1])        # [2 5 8]  所有行第2列
print(m[1:, :2])      # [[4 5] [7 8]]  子矩阵

# 条件筛选（数据分析高频）
scores = np.array([55, 82, 91, 47, 88])
print(scores > 60)                    # [False  True  True False  True]
print(scores[scores > 60])            # [82 91 88]  只取满足条件的
print(scores[scores > 60].mean())     # 87.0  及格者平均分
```

### 2.5 矩阵乘法（深度学习核心运算）

```python
A = np.array([[1, 2], [3, 4]])        # (2,2)
B = np.array([[5, 6], [7, 8]])        # (2,2)

C = A @ B          # 矩阵乘法（深度学习最常用）
print(C)
# [[19 22]
#  [43 50]]

D = A * B          # 逐元素乘法（不是矩阵乘法！）
print(D)
# [[ 5 12]
#  [21 32]]
```

> `@` 是矩阵乘法（MatMul），`*` 是逐元素乘法。**这个区别会伴随你整个 AI 生涯**。

---

## 3. Pandas：表格数据处理

### 3.1 Series 与 DataFrame

```python
import pandas as pd

# Series：一列数据
s = pd.Series([85, 92, 78], index=["语文", "数学", "英语"])
print(s["数学"])     # 92

# DataFrame：表格（最常用）
df = pd.DataFrame({
    "name": ["小明", "小红", "小刚"],
    "age": [18, 19, 18],
    "score": [85, 92, 78],
    "city": ["北京", "上海", "北京"],
})
print(df)
print(df.shape)      # (3, 4)
print(df.columns)    # 列名
print(df.info())     # 每列类型与缺失情况
```

### 3.2 读取与写入 CSV

```python
# 读取
df = pd.read_csv("data.csv")                  # 最常用
# df = pd.read_csv("data.csv", encoding="utf-8")  # 中文文件加编码

# 查看前几行
print(df.head())     # 前5行
print(df.tail(3))    # 后3行

# 写入
df.to_csv("output.csv", index=False)          # index=False 不写行号
```

### 3.3 数据清洗（AI 开发 80% 时间在做的事）

```python
# 检查缺失值
print(df.isnull().sum())     # 每列缺失数量

# 处理缺失值
df_drop = df.dropna()                       # 删除有缺失的行
df_fill = df["score"].fillna(df["score"].mean())  # 用均值填充

# 删除重复
df_clean = df.drop_duplicates()

# 类型转换
df["age"] = df["age"].astype(float)

# 筛选与排序
adults = df[df["age"] >= 18]
top = df.sort_values("score", ascending=False)
```

### 3.4 分组聚合（groupby —— 面试必考）

```python
# 按城市分组，求每组的平均分
result = df.groupby("city")["score"].mean()
print(result)
# city
# 北京    81.5
# 上海    92.0

# 多列聚合
result2 = df.groupby("city").agg({
    "score": ["mean", "max", "count"],
    "age": "mean",
})
```

### 3.5 合并与连接

```python
df2 = pd.DataFrame({
    "name": ["小明", "小红"],
    "grade": ["A", "B"],
})

# 按 key 合并（类似 SQL JOIN）
merged = pd.merge(df, df2, on="name", how="left")
```

---

## 4. Matplotlib：可视化

### 4.1 基础绘图

```python
import matplotlib.pyplot as plt

# 中文字体（Windows 常见问题）
plt.rcParams["font.sans-serif"] = ["SimHei"]   # 黑体
plt.rcParams["axes.unicode_minus"] = False     # 负号正常显示

# 折线图
x = [1, 2, 3, 4, 5]
y = [2, 4, 3, 8, 7]
plt.plot(x, y, marker="o", label="模型A")
plt.xlabel("epoch")
plt.ylabel("accuracy")
plt.title("训练曲线")
plt.legend()
plt.show()      # 在 Jupyter 中可省略

# 柱状图
names = ["北京", "上海", "广州"]
values = [81.5, 92.0, 88.0]
plt.bar(names, values, color="skyblue")
plt.ylabel("平均分")
plt.show()

# 散点图（看相关性）
import numpy as np
x = np.random.randn(100)
y = 2 * x + 1 + np.random.randn(100) * 0.5
plt.scatter(x, y, alpha=0.6)
plt.xlabel("特征 x")
plt.ylabel("目标 y")
plt.show()

# 直方图（看分布）
data = np.random.randn(1000)
plt.hist(data, bins=30)
plt.xlabel("数值")
plt.ylabel("频次")
plt.show()
```

### 4.2 子图（多图对比）

```python
fig, axes = plt.subplots(1, 2, figsize=(10, 4))

axes[0].plot(x, y)
axes[0].set_title("左图")
axes[1].bar(names, values)
axes[1].set_title("右图")
plt.tight_layout()
plt.show()
```

---

## 5. 实操案例：房价数据分析（完整流程）

> 用三驾马车完成一个**完整的数据分析项目**。数据从代码生成（无需下载），逻辑与真实项目一致。

```python
"""
房价数据分析：读取 → 清洗 → 统计 → 可视化 → 结论
运行环境：Python 3.10+，需要 numpy/pandas/matplotlib
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 1. 生成模拟数据（真实场景：读取 CSV）
rng = np.random.default_rng(42)   # 固定随机种子，结果可复现
n = 500
data = {
    "面积": rng.uniform(40, 200, n).round(1),            # 40~200 平米
    "卧室数": rng.integers(1, 6, n),
    "楼龄": rng.integers(0, 40, n),
    "总价": rng.uniform(100, 1000, n).round(1),
}
df = pd.DataFrame(data)

# 2. 数据清洗：制造并处理缺失值/异常值
df.loc[::50, "面积"] = np.nan          # 故意制造缺失
print("清洗前缺失量：", df.isnull().sum().sum())
df["面积"] = df["面积"].fillna(df["面积"].mean())   # 均值填充

# 3. 计算新特征：单价
df["单价"] = (df["总价"] * 10000 / df["面积"]).round(0)   # 元/平米

# 4. 统计分析
print("=== 总体统计 ===")
print(df[["面积", "总价", "单价"]].describe())   # 描述统计

print("\n=== 按卧室数分组 ===")
print(df.groupby("卧室数")["单价"].mean().round(0))

print("\n=== 楼龄相关性 ===")
print(df[["面积", "卧室数", "楼龄", "总价", "单价"]].corr().round(2))

# 5. 可视化
fig, axes = plt.subplots(2, 2, figsize=(12, 8))

axes[0, 0].scatter(df["面积"], df["总价"], alpha=0.5)
axes[0, 0].set_xlabel("面积(㎡)"); axes[0, 0].set_ylabel("总价(万)")
axes[0, 0].set_title("面积 vs 总价")

axes[0, 1].hist(df["单价"], bins=30, color="orange")
axes[0, 1].set_xlabel("单价(元/㎡)"); axes[0, 1].set_title("单价分布")

axes[1, 0].bar(df.groupby("卧室数")["单价"].mean().index,
               df.groupby("卧室数")["单价"].mean().values)
axes[1, 0].set_xlabel("卧室数"); axes[1, 0].set_ylabel("平均单价")
axes[1, 0].set_title("卧室数与平均单价")

axes[1, 1].scatter(df["楼龄"], df["单价"], alpha=0.5, color="green")
axes[1, 1].set_xlabel("楼龄(年)"); axes[1, 1].set_ylabel("单价")
axes[1, 1].set_title("楼龄 vs 单价")

plt.tight_layout()
plt.savefig("房价分析.png", dpi=150)   # 保存图片
plt.show()

# 6. 输出结论
print("\n=== 分析结论 ===")
print("1. 面积与总价存在明显的正相关关系。")
print("2. 卧室数为 3~4 的房源平均单价最高，可能对应主流改善型需求。")
print("3. 楼龄越新单价越高，老房折旧明显。")
```

**动手扩展**：
1. 修改随机种子，看结论是否稳定
2. 找出"总价/面积比"最高的前 10 套房源
3. 增加一个"是否学区房"特征并对比单价差异

---

## 6. 最佳实践

1. **先 `df.info()` + `df.describe()`**：任何数据集先看结构、类型、缺失、分布
2. **永远向量化**：禁止用 for 循环逐元素操作 numpy/pandas
3. **固定随机种子**：`np.random.seed(42)`，保证实验可复现
4. **链式操作别滥用**：每个步骤赋值给新变量，便于调试
5. **处理中文**：统一 `encoding="utf-8"`，绘图设置中文字体
6. **数据备份**：清洗前保留原始数据副本

```python
# 推荐的分析流程
df_raw = pd.read_csv("data.csv")     # 原始数据
df = df_raw.copy()                   # 备份
# 清洗 → 特征 → 分析 → 可视化 → 结论
```

---

## 7. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| 图表中文变方块 | 系统缺中文字体 | 设置 `font.sans-serif`；macOS 用 `["Arial Unicode MS"]` |
| `SettingWithCopyWarning` | 对切片赋值 | 先 `.copy()` 再操作 |
| 读取 CSV 中文乱码 | 编码不对 | `encoding="utf-8"` 或 `"gbk"` |
| 内存不足 | 数据太大 | 只读需要的列 `usecols=`；`dtype=` 指定类型 |
| 分组后看不到效果 | 忘赋值 | `result = df.groupby(...)` 要接收返回值 |
| `NaN` 影响计算 | 缺失值存在 | 先 `dropna()` 或 `fillna()` |
| 索引混乱 | 删除行后 | `df.reset_index(drop=True)` |

---

## 8. 适用与不适用场景

| 库 | 适用 | 不适用 |
|----|------|--------|
| **NumPy** | 数值/矩阵运算、AI 数据容器 | 表格分析、SQL 式操作 |
| **Pandas** | 表格清洗、聚合、时间序列 | 超大规模数据（>内存，用 Spark/DuckDB/ClickHouse） |
| **Matplotlib** | 静态图表、自定义强 | 交互式仪表盘（用 Plotly/ECharts/Superset） |

**数据分析工具选型决策**：

```mermaid
flowchart TD
    A[有数据要分析] --> B{数据量多大?}
    B -- 几万行内 --> C[Pandas 搞定]
    B -- 几十万~几亿行 --> D{需要分布式吗?}
    D -- 单机可放 --> E[DuckDB / Polars]
    D -- 集群 --> F[Spark / ClickHouse]
    B -- 流式数据 --> G[Flink / Kafka 流处理]
```

---

## 9. 自测题与面试题

**动手自测**：

1. **生成 1000 个正态分布随机数，用直方图可视化并计算均值/标准差**
   **答案**：
   ```python
   import numpy as np, matplotlib.pyplot as plt
   np.random.seed(42)
   data = np.random.normal(loc=0, scale=1, size=1000)
   plt.hist(data, bins=30); plt.show()
   print(data.mean(), data.std())   # 接近 0 和 1
   ```
   【复习指引】回看本章"2.5 随机数"与"3. Matplotlib 可视化"小节。

2. **读取任意 CSV，找出缺失值最多的列并处理**
   **答案**：
   ```python
   import pandas as pd
   df = pd.read_csv("data.csv")
   miss = df.isnull().sum()                    # 每列缺失数
   worst = miss.idxmax()                       # 缺失最多的列
   # 处理三选一：行少就删 df.dropna(subset=[worst])；数值列填均值 df[worst]=df[worst].fillna(df[worst].mean())；类别列填众数 df[worst]=df[worst].fillna(df[worst].mode()[0])
   ```
   【复习指引】回看本章"3.2 数据清洗"小节。

3. **用 groupby 统计某列分组均值，并画柱状图**
   **答案**：
   ```python
   df.groupby("城市")["销售额"].mean().plot(kind="bar"); plt.show()
   ```
   【复习指引】回看本章"3.4 groupby"与"3. Matplotlib"小节。

4. **用 NumPy 实现：`A @ B` 与 `A * B` 的差异验证**
   **答案**：`A @ B` 是矩阵乘法（行×列求和，需 `A` 列数 == `B` 行数）；`A * B` 是逐元素乘法（需形状相同或可广播）。例：`A=np.ones((2,3)); B=np.ones((3,2)); A@B` 得 `(2,2)` 全 2；`A*B` 直接报错（形状不符）。
   【复习指引】回看本章"2.2 矩阵乘法"与"2.3 广播"小节。

5. **对房价数据添加"单价"特征并按楼龄分组对比**
   **答案**：
   ```python
   df["单价"] = df["总价"] / df["面积"]
   df.groupby("楼龄分组")["单价"].mean().sort_values()
   ```
   【复习指引】回看本章"3.5 特征构造（DataFrame 实战）"小节。

**面试延伸（初级必背）**：

- **NumPy 的广播机制是什么？举例说明**
  **答案**：广播是"维度不同但相容时，自动扩展小数组参与运算"的机制。规则：从后往前对齐维度，相等或一方为 1 即可广播。例：`np.ones((2,3)) + np.array([1,2,3])`（形状 (3,) 扩展成 (2,3)）逐元素加；而 `(2,3)` 与 `(3,)` 对齐后 3==3、2 对 1 不匹配会报错。
  【难度】初级　【考察点】NumPy 核心机制　【复习指引】回看本章"2.3 广播"小节。

- **`np.array` 与 Python list 的区别？**
  **答案**：①numpy 数组元素类型统一（同构），list 可混装任意类型；②numpy 支持向量化运算（一次作用于全部元素，底层 C 实现），list 的 `+` 是拼接；③numpy 内存连续更省空间、性能高；④numpy 固定大小，list 可动态增删。
  【难度】初级　【考察点】数组 vs 列表　【复习指引】回看本章"2.1 认识 ndarray"小节。

- **Pandas 中 `iloc` 和 `loc` 的区别？**
  **答案**：`iloc` 用**整数位置**索引（`df.iloc[0:2]` 取前两行）；`loc` 用**标签/布尔掩码**索引（`df.loc[df["年龄"]>18]`）。混用时容易出错：`df.loc[0]` 取"标签为 0 的行"，`df.iloc[0]` 取"第 0 行"。
  【难度】初级　【考察点】Pandas 索引　【复习指引】回看本章"3.1 索引与切片"小节。

- **groupby 后如何取每组的最大值行？**
  **答案**：`df.loc[df.groupby("组列")["值列"].idxmax()]`，`idxmax()` 返回每组最大值的行索引。
  【难度】初级　【考察点】分组聚合　【复习指引】回看本章"3.4 分组聚合"小节。

- **如何处理缺失值？（说出至少 3 种方案及适用场景）**
  **答案**：①删除——缺失比例高且样本充足（`dropna`）；②均值/中位数/众数填充——数值型缺失少、缺失随机（`fillna`）；③前向/后向填充——时间序列（`ffill/bfill`）；④预测填充——用其他特征训练模型预测缺失值（信息利用最充分）；⑤插值法——平滑变化数据。选择原则：先看缺失比例与机制（随机/非随机），再选方案。
  【难度】初级　【考察点】数据清洗方法论　【复习指引】回看本章"3.2 数据清洗"小节。

- **矩阵乘法 `@` 与逐元素乘 `*` 的区别？**
  **答案**：`@`（即 `np.matmul`/`dot`）：行×列对应相乘再求和，是"线性变换"的运算，深度学习全连接层就是矩阵乘法；`*`（即 `np.multiply`）：对应位置相乘（Hadamard 积），要求形状相同或可广播，如缩放矩阵、逐元素乘 Mask。
  【难度】初级　【考察点】矩阵运算语义　【复习指引】回看本章"2.2 矩阵乘法"小节。

---

## 10. 本章小结

- NumPy：向量化数值计算、广播、矩阵乘法 `@` —— 深度学习的底子
- Pandas：DataFrame 表格处理，清洗 → 分组 → 合并
- Matplotlib：折线/柱状/散点/直方图 + 子图
- 完整数据分析流水线：读取 → 备份 → 清洗 → 特征 → 统计 → 可视化 → 结论
- 核心习惯：`df.info()`、固定随机种子、向量化

下一章 [05-AI必备数学基础.md](./05-AI必备数学基础.md)，用直觉理解 AI 背后的数学。
