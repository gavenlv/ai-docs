# 代码目录（00-零基础）

本目录存放《00-零基础入门》各章节的配套可运行代码。

## 目录结构

```
code/00-零基础/
├── 03-python/          # 03-Python编程基础
│   └── students.py     # 学生成绩管理系统
├── 04-numpy-pandas/    # 04-Python科学计算
│   └── housing_analysis.py  # 房价数据分析
├── 05-math/            # 05-AI必备数学基础
│   └── gradient_descent.py  # 从零实现梯度下降线性回归
└── 06-first-llm-app/   # 06-第一个AI应用
    └── translator.py   # AI 翻译与润色工具
```

## 环境准备

```powershell
conda activate aibase
pip install numpy pandas matplotlib openai
```

## 运行方式

| 文件 | 命令 |
|------|------|
| students.py | `python students.py` |
| housing_analysis.py | `python housing_analysis.py` |
| gradient_descent.py | `python gradient_descent.py` |
| translator.py | 先设置 `DEEPSEEK_API_KEY` 环境变量，再运行 |

> translator.py 需要有效的 API Key，首次运行前请阅读对应章节第 2 节。
