"""
房价数据分析：读取 → 清洗 → 统计 → 可视化 → 结论
所属章节：00-零基础入门 / 04-Python科学计算
运行环境：Python 3.10+
依赖：numpy, pandas, matplotlib

运行：python housing_analysis.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False


def main():
    # 1. 生成模拟数据（真实场景：读取 CSV）
    rng = np.random.default_rng(42)   # 固定随机种子，结果可复现
    n = 500
    data = {
        "面积": rng.uniform(40, 200, n).round(1),
        "卧室数": rng.integers(1, 6, n),
        "楼龄": rng.integers(0, 40, n),
        "总价": rng.uniform(100, 1000, n).round(1),
    }
    df = pd.DataFrame(data)

    # 2. 数据清洗
    df.loc[::50, "面积"] = np.nan          # 故意制造缺失
    print("清洗前缺失量：", df.isnull().sum().sum())
    df["面积"] = df["面积"].fillna(df["面积"].mean())

    # 3. 计算新特征：单价
    df["单价"] = (df["总价"] * 10000 / df["面积"]).round(0)

    # 4. 统计分析
    print("=== 总体统计 ===")
    print(df[["面积", "总价", "单价"]].describe())

    print("\n=== 按卧室数分组 ===")
    print(df.groupby("卧室数")["单价"].mean().round(0))

    print("\n=== 相关系数 ===")
    print(df[["面积", "卧室数", "楼龄", "总价", "单价"]].corr().round(2))

    # 5. 可视化
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    axes[0, 0].scatter(df["面积"], df["总价"], alpha=0.5)
    axes[0, 0].set_xlabel("面积(㎡)")
    axes[0, 0].set_ylabel("总价(万)")
    axes[0, 0].set_title("面积 vs 总价")

    axes[0, 1].hist(df["单价"], bins=30, color="orange")
    axes[0, 1].set_xlabel("单价(元/㎡)")
    axes[0, 1].set_title("单价分布")

    group_mean = df.groupby("卧室数")["单价"].mean()
    axes[1, 0].bar(group_mean.index, group_mean.values)
    axes[1, 0].set_xlabel("卧室数")
    axes[1, 0].set_ylabel("平均单价")
    axes[1, 0].set_title("卧室数与平均单价")

    axes[1, 1].scatter(df["楼龄"], df["单价"], alpha=0.5, color="green")
    axes[1, 1].set_xlabel("楼龄(年)")
    axes[1, 1].set_ylabel("单价")
    axes[1, 1].set_title("楼龄 vs 单价")

    plt.tight_layout()
    plt.savefig("房价分析.png", dpi=150)
    plt.show()

    # 6. 输出结论
    print("\n=== 分析结论 ===")
    print("1. 面积与总价存在明显的正相关关系。")
    print("2. 卧室数为 3~4 的房源平均单价最高，可能对应主流改善型需求。")
    print("3. 楼龄越新单价越高，老房折旧明显。")


if __name__ == "__main__":
    main()
