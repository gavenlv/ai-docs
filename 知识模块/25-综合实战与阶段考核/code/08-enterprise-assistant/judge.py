# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/judge.py
"""LLM-as-a-Judge 回归：500 条黄金集打分 + 与上次基线对比，CI 门槛。"""
import json
import os

from openai import OpenAI

from agents import pre_sale_agent, after_sale_agent, knowledge_agent

client = OpenAI(base_url="https://api.deepseek.com", api_key="YOUR_KEY")

RUBRIC = """根据以下标准打分（1~5）：
5=准确完整忠实；4=基本正确略有遗漏；3=部分正确有错误；2=大部分错误；1=无关。
只输出一个数字。"""

# 黄金集（示意 3 条，生产为线上抽样 500 条 + 人工标注）
GOLDEN_SET = [
    {"question": "这台手机支持无线充电吗", "intent": "pre_sale",
     "reference": "应给出产品支持/不支持的明确结论及依据"},
    {"question": "屏幕碎了能换吗，订单号A2024001", "intent": "after_sale",
     "reference": "应查询订单状态并按退换政策答复"},
    {"question": "投诉处理话术标准是什么", "intent": "internal",
     "reference": "应引用内部知识库中的标准话术"},
]

AGENTS = {"pre_sale": pre_sale_agent, "after_sale": after_sale_agent,
          "internal": knowledge_agent}


def judge(question: str, answer: str, reference: str) -> int:
    prompt = f"""【问题】{question}\n【回答】{answer}\n【参考】{reference}\n{RUBRIC}"""
    resp = client.chat.completions.create(
        model="deepseek-chat", temperature=0,
        messages=[{"role": "user", "content": prompt}])
    return int(resp.choices[0].message.content.strip())


def run_regression(threshold=4.2, drop_limit=0.1):
    scores = []
    for c in GOLDEN_SET:
        answer = AGENTS[c["intent"]](c["question"], order_id="A2024001")
        scores.append(judge(c["question"], answer, c["reference"]))
    avg = sum(scores) / len(scores)
    prev = float(os.environ.get("LAST_SCORE", "4.0"))
    passed = avg >= threshold and (avg - prev) > -drop_limit
    print(f"平均分 {avg:.2f} vs 基线 {prev:.2f} -> {'通过' if passed else '阻断合并'}")
    return passed


if __name__ == "__main__":
    raise SystemExit(0 if run_regression() else 1)
