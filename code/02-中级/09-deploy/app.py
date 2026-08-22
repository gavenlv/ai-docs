"""02-中级 · 第 9 章配套代码：FastAPI 模型服务（贷款违约预测示例）
运行：pip install fastapi uvicorn scikit-learn joblib
      uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4
测试：浏览器打开 http://localhost:8000/docs
"""
from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import numpy as np

app = FastAPI(title="贷款违约预测 API", version="1.0.0")

# 模型在模块加载时加载一次（常驻内存，勿在请求内加载！）
model = joblib.load("models/lr_model.pkl")
scaler = joblib.load("models/scaler.pkl")


class PredictReq(BaseModel):
    income: float        # 月收入（元）
    debt_ratio: float    # 负债率（0~1）
    history: int         # 历史逾期次数


class PredictResp(BaseModel):
    default_prob: float
    risk_level: str


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=PredictResp)
def predict(req: PredictReq):
    x = scaler.transform([[req.income, req.debt_ratio, req.history]])
    prob = float(model.predict_proba(x)[0, 1])
    level = "高风险" if prob > 0.7 else ("中风险" if prob > 0.3 else "低风险")
    return PredictResp(default_prob=round(prob, 4), risk_level=level)
