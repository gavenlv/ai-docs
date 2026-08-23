"""
可视化过拟合 vs 欠拟合：不同次数的多项式拟合
所属章节：06 模块 01 章（机器学习核心概念）
运行环境：Python 3.10+
依赖：numpy, matplotlib

运行：python overfit_demo.py
"""
import numpy as np
import matplotlib.pyplot as plt
from numpy.polynomial import polynomial as P

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    # 1. 生成数据：真实关系是二次函数 + 噪声
    rng = np.random.default_rng(0)
    x = rng.uniform(-3, 3, 30)
    y_true = 0.5 * x ** 2 + 0.3 * x
    y = y_true + rng.normal(0, 0.6, 30)

    # 2. 不同次数的多项式拟合
    for degree in [1, 2, 10]:
        coef = P.polyfit(x, y, degree)
        xs = np.linspace(-3, 3, 200)
        ys = P.polyval(xs, coef)

        plt.figure(figsize=(6, 4))
        plt.scatter(x, y, alpha=0.7, label="真实数据")
        plt.plot(xs, ys, color="red", linewidth=2, label=f"{degree}次多项式")
        plt.legend()
        plt.title(f"{degree}次多项式拟合")
        plt.show()

        train_err = np.mean((P.polyval(x, coef) - y) ** 2)
        print(f"degree={degree:2d}: 训练误差 MSE = {train_err:.4f}")


if __name__ == "__main__":
    main()
