# 代码目录（01-初级）

本目录存放《01-初级》各章节的配套可运行代码。

## 目录结构

```
code/01-初级/
├── 01-ml-core/          # 01-机器学习核心概念
│   └── overfit_demo.py  # 欠拟合/过拟合可视化
├── 02-ml-algos/         # 02-经典机器学习算法
│   └── titanic.py       # 泰坦尼克多模型对比
├── 05-dl-basics/        # 05-深度学习基础
│   └── nn_numpy.py      # NumPy 手写神经网络
├── 06-pytorch/          # 06-PyTorch入门
│   └── cifar10.py       # CIFAR-10 CNN 训练
└── 08-final-project/    # 08-初级综合实战
    ├── train.py         # 贷款违约预测训练
    └── app.py           # FastAPI 预测服务
```

## 环境准备

```powershell
conda activate aibase
pip install numpy pandas matplotlib scikit-learn xgboost joblib
pip install torch torchvision        # CPU 版
pip install fastapi uvicorn          # 08 章用
```

## 运行方式

| 文件 | 命令 | 说明 |
|------|------|------|
| overfit_demo.py | `python overfit_demo.py` | 弹出 3 张拟合图 |
| titanic.py | `python titanic.py` | 首次运行自动下载数据 |
| nn_numpy.py | `python nn_numpy.py` | 训练约几十秒，弹出决策边界图 |
| cifar10.py | `python cifar10.py` | 首次下载 170MB 数据，CPU 训练 5~15 分钟 |
| train.py + app.py | `python train.py` 后 `python app.py` | 生成模型并启动 API |

> 03、04、07 章代码为教学片段，直接复制章节内代码到 Jupyter 运行即可。
