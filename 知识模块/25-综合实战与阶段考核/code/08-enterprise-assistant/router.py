# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/router.py
"""意图分类路由：规则层零成本拦截 → 小模型兜底。"""
from openai import OpenAI

# 本地 vLLM 部署的 7B 小模型（见 07 章）
small = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")

INTENT_PROMPT = """你是客服意图分类器。把用户问题归为：
- pre_sale 售前（参数/价格/库存/物流时效）
- after_sale 售后（退换/退款/维修/投诉）
- internal 内部知识（话术规范/政策/流程）
- other 其他（无法归类→走人工）
只输出一个词。问题：{question}"""

# 规则层（零成本零延迟，拦截高频问题）
RULE_MAP = {
    "after_sale": ["退", "换", "退款", "维修", "投诉", "坏了"],
    "pre_sale": ["参数", "库存", "多少钱", "发货", "多久到", "尺寸"],
    "internal": ["话术", "规范", "政策", "流程", "标准"],
}


def classify(question: str) -> str:
    for intent, kws in RULE_MAP.items():
        if any(k in question for k in kws):
            return intent
    resp = small.chat.completions.create(
        model="qwen2.5-7b-instruct",
        messages=[{"role": "user",
                   "content": INTENT_PROMPT.format(question=question)}],
        temperature=0,
    )
    return resp.choices[0].message.content.strip()
