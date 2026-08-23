"""
梯度下降从零实现线性回归：y = w*x + b
所属章节：00-零基础入门 / 05-AI必备数学基础
运行环境：Python 3.10+
依赖：numpy, matplotlib

运行：python gradient_descent.py
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    # 1. 生成带噪声的线性数据：真实关系 y = 2x + 3
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 10, 100)
    y_true = 2 * x + 3
    y = y_true + rng.normal(0, 1, 100)      # 加入噪声

    # 2. 初始化参数
    w, b = 0.0, 0.0
    lr = 0.01                               # 学习率
    epochs = 500

    # 3. 梯度下降训练
    for epoch in range(epochs):
        y_pred = w * x + b
        loss = np.mean((y_pred - y) ** 2)   # 均方误差
        dw = np.mean(2 * (y_pred - y) * x)  # d(loss)/dw
        db = np.mean(2 * (y_pred - y))      # d(loss)/db
        w -= lr * dw
        b -= lr * db
        if epoch % 100 == 0:
            print(f"epoch {epoch:3d}: loss={loss:.4f}, w={w:.3f}, b={b:.3f}")

    print(f"\n学到的参数：w={w:.3f}, b={b:.3f}（真实值：w=2, b=3）")

    # 4. 可视化
    plt.scatter(x, y, alpha=0.6, label="真实数据")
    plt.plot(x, w * x + b, color="red", linewidth=2, label="学到的直线")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.title("梯度下降学到的线性回归")
    plt.show()


if __name__ == "__main__":
    main()
