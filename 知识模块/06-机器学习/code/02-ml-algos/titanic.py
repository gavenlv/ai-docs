"""
泰坦尼克号生存预测：多算法对比
所属章节：06 模块 02 章（经典机器学习算法）
运行环境：Python 3.10+
依赖：pandas, sklearn

运行：python titanic.py
"""
import pandas as pd
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score


def main():
    # 1. 数据
    titanic = fetch_openml("titanic", version=1, as_frame=True, parser="pandas")
    df = titanic.frame

    # 2. 简化特征 + 构造
    df = df[["pclass", "sex", "age", "sibsp", "parch", "fare", "survived"]].copy()
    df["sex"] = (df["sex"] == "female").astype(int)
    df["age"].fillna(df["age"].median(), inplace=True)
    df["family"] = df["sibsp"] + df["parch"]

    X = df.drop(columns=["survived"])
    y = df["survived"].astype(int)

    # 3. 划分 + 标准化（先切分再 fit！）
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    scaler = StandardScaler().fit(X_train)
    X_train_s = scaler.transform(X_train)
    X_test_s = scaler.transform(X_test)

    # 4. 多模型对比
    models = {
        "逻辑回归": LogisticRegression(max_iter=1000),
        "KNN": KNeighborsClassifier(n_neighbors=5),
        "朴素贝叶斯": GaussianNB(),
        "SVM": SVC(probability=True),
        "随机森林": RandomForestClassifier(n_estimators=100, random_state=42),
    }

    print(f"{'模型':<10}{'准确率':<10}{'F1':<10}{'AUC':<10}")
    print("-" * 40)
    for name, model in models.items():
        model.fit(X_train_s, y_train)
        y_pred = model.predict(X_test_s)
        acc = accuracy_score(y_test, y_pred)
        f1 = f1_score(y_test, y_pred)
        auc = roc_auc_score(y_test, model.predict_proba(X_test_s)[:, 1])
        print(f"{name:<10}{acc:<10.3f}{f1:<10.3f}{auc:<10.3f}")


if __name__ == "__main__":
    main()
