# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/agents.py
"""三个子 Agent：售前 / 售后（带工具+人工审批）/ 内部知识。"""
from retrieval import hybrid_retrieve


def call_order_api(order_id: str):
    """查询订单（真实项目对接订单系统）。示意：模拟订单。"""
    if not order_id:
        return None
    return {"order_id": order_id, "status": "已完成",
            "amount": 1299, "returnable": True}


def is_sensitive(question: str) -> bool:
    return any(k in question for k in ["投诉", "12315", "曝光", "媒体"])


def human_approve(action: str, reason: str) -> bool:
    """人工审批（LangGraph interrupt 挂起）。示意：打印后放行。"""
    print(f"[审批挂起] {action} | {reason}")
    return True


def pre_sale_agent(question: str, **kwargs):
    docs, refs = hybrid_retrieve(question, top_k=3)
    return f"根据产品资料（{refs[0]['source']}）：{question} 的建议答复。"


def after_sale_agent(question: str, user_id: str = "", order_id: str = "", **kwargs):
    order = call_order_api(order_id)
    if order is None:
        return "无法找到订单，请核对订单号后再试。"
    policy, _ = hybrid_retrieve("退换货政策", top_k=1)
    if order["amount"] > 2000 or is_sensitive(question):
        ok = human_approve(f"退款 {order['amount']} 元",
                           "大额退款或敏感投诉需人工审批")
        if not ok:
            return "已转人工客服处理，请稍候。"
    return (f"您的订单 {order_id} 状态为{order['status']}，符合退换政策"
            f"（依据：{policy[0]}）。可以申请退换，已为您转接处理。")


def knowledge_agent(question: str, **kwargs):
    docs, _ = hybrid_retrieve(question, top_k=2)
    return f"内部知识参考：{docs[0]}（请在话术库中引用）。"


if __name__ == "__main__":
    print(pre_sale_agent("这台手机支持无线充电吗"))
    print(after_sale_agent("屏幕碎了能换吗", order_id="A2024001"))
    print(knowledge_agent("投诉处理话术标准"))
