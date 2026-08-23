"""
train.py - 贷款违约预测（训练部分）
所属章节：25 模块 01 章（初级综合实战）
运行环境：Python 3.10+
依赖：numpy, pandas, scikit-learn, xgboost, joblib

运行：python train.py
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, classification_report
import xgboost as xgb
import joblib


def build_data():
    rng = np.random.default_rng(2024)
    n = 20000
    df = pd.DataFrame({
        "年龄": rng.integers(18, 65, n),
        "收入": np.abs(rng.lognormal(10, 0.7, n)).round(0),
        "负债比": np.clip(rng.normal(0.35, 0.15, n), 0, 1).round(3),
        "信用分": np.clip(rng.normal(650, 80, n), 300, 850).astype(int),
        "贷款金额": rng.uniform(1000, 50000, n).round(0),
        "工作年限": np.clip(rng.normal(5, 3, n), 0, 40).round(1),
        "教育水平": rng.choice(["高中", "本科", "硕士", "博士"], n),
        "婚姻状况": rng.choice(["未婚", "已婚", "离异"], n),
    })
    logit = (-0.004 * df["信用分"] + 1.2 * df["负债比"]
             - 0.00002 * df["收入"] + 0.02 * df["贷款金额"] / 1000
             + rng.normal(0, 0.8, n))
    df["违约"] = (1 / (1 + np.exp(-logit)) > 0.5).astype(int)
    df.loc[::50, "收入"] = np.nan
    return df


def main():
    df = build_data()
    print("违约率:", df["违约"].mean().round(3))

    X = df.drop(columns=["违约"])
    y = df["违约"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    numeric_features = ["年龄", "收入", "负债比", "信用分", "贷款金额", "工作年限"]
    categorical_features = ["教育水平", "婚姻状况"]

    for c in numeric_features:
        X_train[c] = X_train[c].fillna(X_train[c].median())
        X_test[c] = X_test[c].fillna(X_train[c].median())

    preprocessor = ColumnTransformer([
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_features),
    ])

    models = {
        "逻辑回归": Pipeline([
            ("pre", preprocessor),
            ("model", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]),
        "随机森林": Pipeline([
            ("pre", preprocessor),
            ("model", RandomForestClassifier(n_estimators=150, random_state=42,
                                             class_weight="balanced", n_jobs=-1)),
        ]),
        "XGBoost": Pipeline([
            ("pre", preprocessor),
            ("model", xgb.XGBClassifier(n_estimators=200, learning_rate=0.05,
                                        max_depth=6, random_state=42,
                                        eval_metric="logloss")),
        ]),
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    results = {}
    for name, pipe in models.items():
        pipe.fit(X_train, y_train)
        cv_auc = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        test_auc = roc_auc_score(y_test, pipe.predict_proba(X_test)[:, 1])
        results[name] = (cv_auc.mean(), cv_auc.std(), test_auc)
        print(f"{name:<8} CV AUC={cv_auc.mean():.4f}±{cv_auc.std():.4f}  "
              f"Test AUC={test_auc:.4f}")

    best_name = max(results, key=lambda k: results[k][0])
    best_pipe = models[best_name]
    print(f"\n最佳模型：{best_name}")

    y_pred = (best_pipe.predict_proba(X_test)[:, 1] > 0.3).astype(int)
    print(classification_report(y_test, y_pred, target_names=["未违约", "违约"]))

    joblib.dump(best_pipe, "loan_model.joblib")
    print("模型已保存：loan_model.joblib")


if __name__ == "__main__":
    main()
