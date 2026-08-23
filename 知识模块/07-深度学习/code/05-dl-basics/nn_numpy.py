"""
NumPy 从零实现 2 层神经网络（二分类，环形数据）
所属章节：07 模块 01 章（深度学习基础）
运行环境：Python 3.10+
依赖：numpy, matplotlib

运行：python nn_numpy.py
"""
import numpy as np
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))


def relu(z):
    return np.maximum(0, z)


def main():
    # 1. 生成二分类数据（两个环状区域）
    rng = np.random.default_rng(0)
    n = 200
    theta = rng.uniform(0, 2 * np.pi, n)
    r1, r2 = rng.uniform(0.8, 1.2, n), rng.uniform(1.8, 2.2, n)
    X = np.vstack([
        np.column_stack([r1 * np.cos(theta), r1 * np.sin(theta)]),
        np.column_stack([r2 * np.cos(theta), r2 * np.sin(theta)]),
    ])
    y = np.array([0] * n + [1] * n)

    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    # 2. 初始化参数
    input_size, hidden_size, output_size = 2, 4, 1
    rng = np.random.default_rng(42)
    W1 = rng.standard_normal((input_size, hidden_size)) * 0.5
    b1 = np.zeros(hidden_size)
    W2 = rng.standard_normal((hidden_size, output_size)) * 0.5
    b2 = np.zeros(output_size)

    lr, epochs = 1.0, 300

    # 3. 训练
    yv = y.reshape(-1, 1)          # (400,) → (400,1)，避免与 A2 广播成矩阵
    for epoch in range(epochs):
        Z1 = X @ W1 + b1
        A1 = relu(Z1)
        Z2 = A1 @ W2 + b2
        A2 = sigmoid(Z2)
        loss = -np.mean(yv * np.log(A2 + 1e-12) + (1 - yv) * np.log(1 - A2 + 1e-12))

        # 反向传播
        dA2 = (A2 - yv) / len(X)
        dW2 = A1.T @ dA2
        db2 = np.sum(dA2, axis=0)
        dA1 = dA2 @ W2.T
        dZ1 = dA1 * (Z1 > 0)
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        # 更新
        W2 -= lr * dW2
        b2 -= lr * db2
        W1 -= lr * dW1
        b1 -= lr * db1

        if epoch % 50 == 0:
            print(f"epoch {epoch:3d}: loss = {loss:.4f}")

    # 4. 评估
    Z1 = X @ W1 + b1
    A1 = relu(Z1)
    A2 = sigmoid(A1 @ W2 + b2)
    pred = (A2 > 0.5).astype(int).flatten()
    acc = np.mean(pred == y)
    print(f"\n训练准确率: {acc:.2%}")

    # 5. 决策边界
    xx, yy = np.meshgrid(np.linspace(-2.6, 2.6, 150), np.linspace(-2.6, 2.6, 150))
    grid = np.c_[xx.ravel(), yy.ravel()]
    Z1g = grid @ W1 + b1
    A1g = relu(Z1g)
    A2g = sigmoid(A1g @ W2 + b2).reshape(xx.shape)

    plt.contourf(xx, yy, A2g, levels=20, cmap="RdBu", alpha=0.7)
    plt.colorbar(label="预测概率")
    plt.scatter(X[y == 0, 0], X[y == 0, 1], c="blue", label="类别0", edgecolors="k")
    plt.scatter(X[y == 1, 0], X[y == 1, 1], c="red", label="类别1", edgecolors="k")
    plt.title("NumPy 神经网络的决策边界")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
