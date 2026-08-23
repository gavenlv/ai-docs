# 01 · Python 编程基础

> **本章目标**：掌握 AI 开发所需的 Python 核心语法，能独立编写 200 行以上程序
> **前置要求**：完成 02 模块（开发环境搭建）
> **预计时长**：1~2 周（每天 2~3 小时）
> **配套代码**：`知识模块/03-Python编程/code/`

---

## 1. 概念解析：Python 为什么是 AI 的第一语言

| 优势 | 说明 |
|------|------|
| 语法简洁 | 接近自然语言，上手快 |
| 生态无敌 | AI 库全部 Python 优先：PyTorch、NumPy、transformers |
| 胶水语言 | 性能瓶颈可调用 C/C++（numpy 底层就是 C） |
| 社区庞大 | 任何问题都有现成答案 |

**Python 的代码风格**：缩进即语法（4 个空格）。看到缩进就代表"代码块"。

---

## 2. 变量与数据类型

### 2.1 变量：给数据起名字

```python
# 变量 = 给值贴标签
name = "小明"        # 字符串 str
age = 18             # 整数 int
height = 1.75        # 浮点数 float
is_student = True    # 布尔 bool
```

### 2.2 四种容器（重点）

```python
# 列表 list：有序、可改 [ ]
fruits = ["苹果", "香蕉", "橙子"]
fruits.append("西瓜")        # 末尾添加
print(fruits[0])             # 索引从 0 开始 → 苹果
print(fruits[-1])            # 负数从末尾 → 西瓜
print(fruits[1:3])           # 切片 [起始:结束:步长] → ['香蕉','橙子']

# 元组 tuple：有序、不可改 ( )
point = (3, 5)
# point[0] = 9  # 报错！元组不可修改

# 字典 dict：键值对 { }，查找超快
student = {"name": "小明", "age": 18, "score": 92.5}
print(student["name"])       # 小明
student["score"] = 95        # 修改
student["city"] = "北京"     # 新增

# 集合 set：无序、去重 { }
tags = {"ai", "python", "ai"}
print(tags)                  # {'ai', 'python'} 自动去重
```

```mermaid
flowchart TD
    A[容器] --> B[list 列表<br/>有序/可改/可重复<br/>购物清单]
    A --> C[tuple 元组<br/>有序/不可改<br/>坐标点]
    A --> D[dict 字典<br/>键值对/查找快<br/>通讯录]
    A --> E[set 集合<br/>无序/去重<br/>标签库]
```

### 2.3 类型转换与判断

```python
age_str = "18"
age_num = int(age_str)       # 字符串 → 数字
pi_str = str(3.14)           # 数字 → 字符串
print(type(age_num))         # <class 'int'>
```

---

## 3. 流程控制

### 3.1 条件判断

```python
score = 85

if score >= 90:
    grade = "A"
elif score >= 80:
    grade = "B"              # 命中这里
else:
    grade = "C"

print(f"成绩等级：{grade}")   # f-string 格式化：{} 里放变量
```

### 3.2 循环

```python
# for 循环：遍历
for fruit in ["苹果", "香蕉", "橙子"]:
    print(fruit)

for i in range(5):           # 0,1,2,3,4
    print(i, end=" ")        # 0 1 2 3 4

# while 循环：条件满足就一直跑（小心死循环！）
count = 0
while count < 3:
    print("第", count, "次")
    count += 1               # 别忘了更新条件变量

# break 提前结束，continue 跳过本次
for n in range(10):
    if n == 3:
        continue             # 跳过 3
    if n == 6:
        break                # 到 6 结束
    print(n, end=" ")        # 0 1 2 4 5
```

### 3.3 列表推导式（AI 代码高频，必会）

```python
# 传统写法
squares = []
for x in range(10):
    squares.append(x ** 2)

# 推导式写法（一行搞定）
squares = [x ** 2 for x in range(10)]

# 带条件的推导式
even_squares = [x ** 2 for x in range(10) if x % 2 == 0]
print(even_squares)          # [0, 4, 16, 36, 64]
```

---

## 4. 函数：代码的"积木"

```python
def calculate_bmi(weight_kg, height_m):
    """计算 BMI：文档字符串，说明函数用途"""
    bmi = weight_kg / (height_m ** 2)
    return round(bmi, 1)

# 调用
result = calculate_bmi(70, 1.75)      # 位置参数
result2 = calculate_bmi(height_m=1.75, weight_kg=70)  # 关键字参数
print(result)  # 22.9

# 默认参数
def greet(name, greeting="你好"):
    return f"{greeting}，{name}！"

print(greet("小明"))          # 你好，小明！
print(greet("小红", "早上好"))  # 早上好，小红！

# lambda：匿名小函数（AI 代码常见）
square = lambda x: x ** 2
print(square(5))             # 25
```

### 函数设计原则（最佳实践）

```mermaid
flowchart LR
    A[单一职责<br/>一个函数只做一件事] --> B[命名清晰<br/>compute_bmi 而非 f1]
    B --> C[加文档字符串<br/>docstring 说明用途]
    C --> D[避免魔法数字<br/>常量命名]
```

---

## 5. 类与对象：面向对象入门

AI 代码（PyTorch、transformers）大量使用类，必须看得懂。

```python
class Student:
    # 构造方法：创建对象时自动执行
    def __init__(self, name, score):
        self.name = name       # self = 对象自己
        self.score = score

    # 方法：对象的行为
    def is_pass(self):
        return self.score >= 60

    def describe(self):
        return f"{self.name} 成绩 {self.score}，{'及格' if self.is_pass() else '不及格'}"

# 创建对象
s1 = Student("小明", 85)
s2 = Student("小红", 45)

print(s1.describe())   # 小明 成绩 85，及格
print(s2.describe())   # 小红 成绩 45，不及格
```

**只需记住**：
- `class 类名:` 定义类，类名用大驼峰（StudentData）
- `__init__` 是构造方法，`self` 表示对象自己
- 方法调用：`对象.方法()`

---

## 6. 文件读写与异常处理

### 6.1 文件读写

```python
# 写文件（覆盖模式 w，追加模式 a）
with open("notes.txt", "w", encoding="utf-8") as f:
    f.write("第一条笔记\n")
    f.write("第二条笔记\n")

# 读文件（with 自动关闭文件）
with open("notes.txt", "r", encoding="utf-8") as f:
    content = f.read()
print(content)

# 逐行读取
with open("notes.txt", "r", encoding="utf-8") as f:
    for line in f:
        print(line.strip())   # strip 去掉换行
```

### 6.2 异常处理（防崩溃）

```python
try:
    num = int(input("请输入一个数字："))   # 输入 abc 会报错
    result = 10 / num                     # 输入 0 会报错
    print("结果是", result)
except ValueError:
    print("错误：请输入数字！")
except ZeroDivisionError:
    print("错误：不能除以 0！")
except Exception as e:                    # 兜底
    print(f"未知错误：{e}")
else:
    print("没有发生错误")
finally:
    print("无论是否出错都执行")
```

> **AI 开发里异常处理是常态**：API 超时、网络中断、数据格式异常，都要 try/except 兜底。

---

## 7. 常用标准库（AI 开发高频）

```python
import os
import json
import re
from collections import Counter, defaultdict
from datetime import datetime

# os：路径与文件操作
print(os.getcwd())                    # 当前目录
# os.makedirs("data/raw", exist_ok=True)  # 创建目录

# json：AI 开发最常用（数据交换、API 响应）
data = {"name": "小明", "scores": [85, 92, 78]}
json_str = json.dumps(data, ensure_ascii=False)   # 字典 → JSON 字符串
print(json_str)                                  # {"name": "小明", ...}
back = json.loads(json_str)                      # JSON 字符串 → 字典
print(back["scores"])                            # [85, 92, 78]

# re：正则，提取模式
text = "订单号 AB-2024-001 已发货"
match = re.search(r"AB-\d{4}-\d{3}", text)
print(match.group() if match else "未找到")       # AB-2024-001

# Counter：计数（数据分析常用）
words = ["apple", "banana", "apple", "apple", "orange"]
print(Counter(words))                  # Counter({'apple': 3, ...})

# datetime：时间处理
now = datetime.now()
print(now.strftime("%Y-%m-%d %H:%M:%S"))
```

---

## 8. 实操案例：学生成绩管理系统（综合练习）

> 把本章所有知识点串起来。**要求独立完成后再对照代码**。

```python
"""
学生成绩管理系统 v1.0
功能：添加学生、查看学生、计算统计、保存到文件、读取文件
运行环境：Python 3.10+
"""
import json
import os

DATA_FILE = "students.json"


class StudentManager:
    def __init__(self):
        self.students = {}   # {学号: {name, scores列表}}

    def add_student(self, sid, name, scores):
        self.students[sid] = {"name": name, "scores": scores}
        print(f"已添加：{name}")

    def average(self, sid):
        """计算某学生平均分"""
        if sid not in self.students:
            raise KeyError(f"学号 {sid} 不存在")
        scores = self.students[sid]["scores"]
        return sum(scores) / len(scores)

    def rank(self):
        """按平均分从高到低排名"""
        result = []
        for sid, info in self.students.items():
            result.append((self.average(sid), sid, info["name"]))
        result.sort(reverse=True)
        return result

    def save(self):
        with open(DATA_FILE, "w", encoding="utf-8") as f:
            json.dump(self.students, f, ensure_ascii=False, indent=2)
        print("已保存到", DATA_FILE)

    def load(self):
        if os.path.exists(DATA_FILE):
            with open(DATA_FILE, "r", encoding="utf-8") as f:
                self.students = json.load(f)
            print("已加载", len(self.students), "条记录")


def main():
    manager = StudentManager()
    manager.load()

    while True:
        print("\n=== 学生成绩管理系统 ===")
        print("1. 添加学生  2. 查看排名  3. 保存  4. 退出")
        choice = input("请选择：")

        try:
            if choice == "1":
                sid = input("学号：")
                name = input("姓名：")
                scores_str = input("成绩（逗号分隔）：")
                scores = [float(s) for s in scores_str.split(",")]
                manager.add_student(sid, name, scores)
            elif choice == "2":
                for avg, sid, name in manager.rank():
                    print(f"{name}（{sid}）平均分 {avg:.1f}")
            elif choice == "3":
                manager.save()
            elif choice == "4":
                break
            else:
                print("无效选项")
        except Exception as e:
            print(f"出错了：{e}")


if __name__ == "__main__":
    main()
```

**运行**：
```powershell
conda activate aibase
python students.py
```

**动手扩展练习**：
1. 增加"删除学生"功能
2. 增加"找出不及格学生"功能
3. 用列表推导式实现"所有平均分 > 80 的学生名单"

---

## 9. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| `IndexError: list index out of range` | 索引超范围 | 检查长度，用 `len()` |
| `KeyError: 'xxx'` | 字典键不存在 | 用 `dict.get(key, 默认值)` |
| `TypeError: can only concatenate str` | 字符串和数字相加 | `str(数字)` 或 f-string |
| 列表修改后另一个也变了 | 浅拷贝共享引用 | 用 `copy.deepcopy()` |
| `SyntaxError` 缩进问题 | 缩进不一致 | 统一 4 空格，别混 Tab |
| 中文乱码 | 编码问题 | 文件读写加 `encoding="utf-8"` |
| 全局变量在函数内改不了 | 作用域 | 函数内用 `global` 或传参返回 |

**可变对象陷阱（面试常考）**：

```python
# 反例：默认参数用可变对象
def add_item(item, lst=[]):     # ❌ 默认列表被共享
    lst.append(item)
    return lst

print(add_item(1))  # [1]
print(add_item(2))  # [1, 2]  ← 不是 [2]！

# 正解：用 None
def add_item(item, lst=None):
    if lst is None:
        lst = []
    lst.append(item)
    return lst
```

---

## 10. 适用与不适用场景

**Python 适用**：
- AI/数据科学/脚本自动化
- 快速原型与 Web 后端（FastAPI/Django）
- 测试与工具开发

**Python 不适用**（这些场景选别的语言）：
- 极致性能（游戏引擎、高频交易）→ C++/Rust
- 移动端原生 App → Swift/Kotlin
- 前端界面 → JavaScript/TypeScript

**AI 开发里 Python 与其他语言的配合**：
```mermaid
flowchart LR
    A[Python 上层逻辑<br/>模型/数据/API] --> B[C/C++ 底层计算<br/>numpy/torch 内核]
    B --> C[GPU 并行<br/>CUDA]
    A --> D[前端展示<br/>JS/TS]
```

---

## 11. 自测题与面试题

**基础自测（动手做）**：

1. **创建字典存 3 个学生的姓名和成绩，按成绩从高到低输出**
   **答案**：
   ```python
   scores = {"张三": 88, "李四": 95, "王五": 72}
   for name, score in sorted(scores.items(), key=lambda x: x[1], reverse=True):
       print(name, score)
   # 李四 95 / 张三 88 / 王五 72
   ```
   【复习指引】回看本章"2.2 字典 dict"与"5.2 lambda"小节。

2. **用列表推导式生成 `[0, 1, 4, 9, 16, 25]`**
   **答案**：`[x**2 for x in range(6)]`。
   【复习指引】回看本章"3.3 列表推导式"小节。

3. **写函数 `is_prime(n)` 判断质数**
   **答案**：
   ```python
   def is_prime(n):
       if n < 2: return False
       for i in range(2, int(n**0.5) + 1):
           if n % i == 0: return False
       return True
   ```
   遍历到 `√n` 即可，因为若 n 有因子，必然有一半 ≤ √n。
   【复习指引】回看本章"4. 函数"小节。

4. **读取一个 txt 文件并统计每个词出现次数（用 Counter）**
   **答案**：
   ```python
   from collections import Counter
   with open("text.txt", encoding="utf-8") as f:
       words = f.read().split()
   print(Counter(words))
   ```
   【复习指引】回看本章"7.1 文件读写"与"6.3 collections 常用"小节。

5. **用类实现一个"计数器"，支持 add() 和 value()**
   **答案**：
   ```python
   class Counter:
       def __init__(self):
           self.count = 0
       def add(self):
           self.count += 1
       def value(self):
           return self.count
   ```
   【复习指引】回看本章"5. 类与对象"小节。

**面试延伸（初级必背）**：

- **Python 的 GIL 是什么？影响什么？**
  **答案**：GIL（全局解释器锁）是 CPython 解释器的一个互斥锁，保证同一时刻只有一个线程执行 Python 字节码。影响：多线程对 CPU 密集型任务没有加速（本质串行）；对 I/O 密集型任务影响小（阻塞时释放 GIL）。缓解：CPU 密集用多进程 `multiprocessing` 或 C 扩展（numpy 底层不受 GIL 限制）。
  【难度】初级　【考察点】Python 并发模型　【复习指引】回看本章"8. 常见问题"（并发相关说明）。

- **深拷贝和浅拷贝的区别？**
  **答案**：浅拷贝（`copy.copy`）只复制最外层容器，内层可变对象仍共享引用——改内层会互相影响；深拷贝（`copy.deepcopy`）递归复制所有层，得到完全独立的对象。默认切片 `[:]`、`list()` 等都是浅拷贝。
  【难度】初级　【考察点】可变对象与引用　【复习指引】回看本章"8. 常见问题：可变对象陷阱"。

- **列表和元组的区别？**
  **答案**：列表可变（可增删改），元组不可变（创建后不能修改）。元组可作字典键、set 元素（因为可哈希），列表不行。性能上元组略快、更省内存。语义上：列表是"一组同类数据"，元组是"固定结构的记录"（如 `(x, y)` 坐标）。
  【难度】初级　【考察点】容器类型　【复习指引】回看本章"2. 容器"小节。

- **装饰器是什么？写一个简单的**
  **答案**：装饰器是"接收函数、返回增强后函数"的高阶函数，用 `@语法糖` 在不改原函数代码的前提下增加功能（如计时、日志）。
  ```python
  import time
  def timer(func):
      def wrapper(*args, **kwargs):
          start = time.time()
          r = func(*args, **kwargs)
          print(f"{func.__name__} 耗时 {time.time()-start:.4f}s")
          return r
      return wrapper

  @timer
  def slow():
      time.sleep(0.1)
  slow()  # slow 耗时 0.1001s
  ```
  【难度】初级　【考察点】闭包与高阶函数　【复习指引】回看本章"4.5 闭包"与"6.2 装饰器基础"小节。

- **`is` 和 `==` 的区别？**
  **答案**：`==` 比较"值是否相等"（调用 `__eq__`）；`is` 比较"是否是同一个对象"（内存地址）。例：`a = [1,2]; b = [1,2]` 时 `a == b` 为 True，`a is b` 为 False。对不可变小整数/短字符串 Python 有缓存，`is` 可能为 True，但判断身份应始终用 `is`（如 `x is None`）。
  【难度】初级　【考察点】对象身份与值　【复习指引】回看本章"8. 常见问题"。

- **可变对象作为默认参数为什么有坑？**
  **答案**：默认参数在**函数定义时只求值一次**，之后每次调用复用同一个对象。若默认值是可变对象（如 `def f(lst=[])`），多次调用累积修改会污染下次调用。正确写法：默认用 `None`，函数体内再创建：`def f(lst=None): if lst is None: lst = []`。
  【难度】初级　【考察点】默认参数机制　【复习指引】回看本章"8. 常见问题：可变对象陷阱"。

---

## 12. 本章小结

- 变量、四类容器（list/tuple/dict/set）、条件、循环、推导式
- 函数用"单一职责 + 清晰命名 + 文档字符串"
- 类：`__init__` + `self` + 方法；看得懂即可
- 文件读写用 `with open(...)`，异常用 `try/except`
- AI 高频标准库：`json`、`os`、`re`、`collections`
- 已完成一个 200 行的学生成绩管理系统

下一章 [04-Python科学计算.md](./04-Python科学计算.md)，进入 AI 的核心工具：NumPy / Pandas / Matplotlib。
