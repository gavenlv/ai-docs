"""
app.py - 贷款违约预测 API
所属章节：25 模块 01 章（初级综合实战）
依赖：fastapi, uvicorn, joblib, pandas
前置：先运行 train.py 生成 loan_model.joblib

启动：uvicorn app:app --reload --port 8000
文档：http://127.0.0.1:8000/docs
"""
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

app = FastAPI(title="贷款违约预测 API", version="1.0")
model = joblib.load("loan_model.joblib")


class LoanRequest(BaseModel):
    age: int
    income: float
    debt_ratio: float
    credit_score: int
    loan_amount: float
    work_years: float
    education: str
    marital_status: str


@app.get("/")
def root():
    return {"message": "贷款违约预测服务", "docs": "/docs"}


@app.post("/predict")
def predict(req: LoanRequest):
    sample = pd.DataFrame([{
        "年龄": req.age, "收入": req.income, "负债比": req.debt_ratio,
        "信用分": req.credit_score, "贷款金额": req.loan_amount,
        "工作年限": req.work_years, "教育水平": req.education,
        "婚姻状况": req.marital_status,
    }])
    proba = float(model.predict_proba(sample)[0, 1])
    label = "违约" if proba >= 0.3 else "正常"
    return {"违约概率": round(proba, 4), "建议": label}


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
