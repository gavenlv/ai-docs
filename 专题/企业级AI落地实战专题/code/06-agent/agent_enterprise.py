# 专题/企业级AI落地实战专题/code/06-agent/agent_enterprise.py
"""企业客服 Agent 主循环（白名单 + 高危审批 + 人工兜底）。

用法：
    python agent_enterprise.py            # 无需 Key：规则版意图识别，交互式演示
    python agent_enterprise.py --auto     # 审批自动放行（教学演示，免手动输入）
    python agent_enterprise.py --llm      # 需 DEEPSEEK_API_KEY：意图识别换 LLM

演示会话示例：
    你: 查一下订单 10086 的物流          -> 低危工具，白名单放行
    你: 我要退款，订单 10086，金额 500   -> 高危工具，先审批后执行
    你: 随便说点别的                     -> 识别失败，转人工兜底

工程要点：
1. 白名单是代码级硬边界：意图识别正确但工具不在白名单内，照样抛 PermissionError；
2. 高危操作"先挂起后执行"：审批不通过就不执行；
3. 兜底是默认策略：识别失败宁可转人工，绝不硬答。
"""
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

from tool_registry import ToolRegistry, AGENT_WHITELIST, RISK_HIGH, build_registry
from human_approval import ApprovalService

# ---------- 意图识别（规则版；--llm 模式用 LLM 分类） ----------

INTENT_PATTERNS: List[Tuple[str, List[str]]] = [
    ("query_order",    ["查.*订单", "订单.*状态", "订单.*到哪"]),
    ("query_logistics", ["物流", "快递", "运单", "发货.*了"]),
    ("query_points",   ["积分", "查.*分"]),
    ("modify_address", ["改地址", "修改地址", "换地址"]),
    ("refund",         ["退款", "退钱", "退货退款"]),
    ("complaint",      ["投诉", "举报", "赔偿"]),
]

# 敏感/情绪化关键词：命中即转人工（兜底）
HUMAN_TRIGGERS = ["人工", "真人", "投诉你", "我要曝光", "法律", "律师"]


def detect_intent(message: str) -> str:
    """规则版意图识别：返回意图名或 'unknown'。"""
    for intent, patterns in INTENT_PATTERNS:
        for pat in patterns:
            if re.search(pat, message):
                return intent
    return "unknown"


def extract_args(intent: str, message: str) -> Dict:
    """从用户消息中抽取工具参数（教学演示版，真实场景由 LLM 抽取）。"""
    args: Dict = {}
    m = re.search(r"订单\s*([0-9A-Za-z\-]+)", message)
    if m:
        args["order_id"] = m.group(1)
    m = re.search(r"金额\s*(\d+)", message)
    if m:
        args["amount"] = float(m.group(1))
    if intent == "modify_address":
        args["new_address"] = "上海市浦东新区 XX 路 1 号"   # 演示默认值
    return args


def detect_intent_llm(message: str) -> str:
    """LLM 版意图识别（--llm 模式；需要 DEEPSEEK_API_KEY）。"""
    from openai import OpenAI  # 延迟导入：无 Key 时不影响规则模式

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("--llm 模式需要环境变量 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    names = [n for n, _ in INTENT_PATTERNS] + ["unknown", "human"]
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "system",
                   "content": f"把用户消息分类为以下意图之一：{','.join(names)}。只输出意图名。"},
                  {"role": "user", "content": message}],
        temperature=0.0)
    return (resp.choices[0].message.content or "unknown").strip().lower()


# ---------- 主循环 ----------

def run_agent(message: str, registry: ToolRegistry,
              approvals: ApprovalService, use_llm: bool = False) -> str:
    """客服 Agent 主循环：识别 -> 白名单/审批 -> 执行 -> 兜底转人工。"""
    # 0) 用户明确要求转人工：最高优先级，直接转（信任底线）
    if any(t in message for t in HUMAN_TRIGGERS):
        return "【转人工】好的，已为您转接人工客服，请稍候。"

    # 1) 意图识别
    intent = detect_intent_llm(message) if use_llm else detect_intent(message)
    if intent == "human":
        return "【转人工】已为您转接人工客服。"
    if intent == "unknown":
        return "【转人工】抱歉没太明白您的意思，已为您转接人工客服。"   # 人工兜底

    # 2) 高危：先审批后执行
    if intent in ("refund", "complaint"):
        return handle_high_risk(intent, message, registry, approvals)

    # 3) 低危/中危：白名单内直接执行（modify_address 等中危走轻量确认）
    return handle_low_risk(intent, message, registry)


def handle_high_risk(intent: str, message: str, registry: ToolRegistry,
                     approvals: ApprovalService) -> str:
    """高危操作：挂起审批后再执行。审批不通过 -> 礼貌拒绝并给替代方案。"""
    args = extract_args(intent, message)
    tool_name = "refund" if intent == "refund" else "create_ticket"
    req = approvals.submit(agent="客服Agent", tool=tool_name, arguments=args,
                           reason=f"用户请求：{message}")
    if not approvals.is_approved(req):
        return "【未执行】该操作未获得审批。您可以联系人工客服处理。"
    result = registry.execute("客服Agent", tool_name, args, approved_by=req.decided_by)
    return f"【已完成】{result['result']}（审批单号 {req.rid}）"


def handle_low_risk(intent: str, message: str, registry: ToolRegistry) -> str:
    """低危/中危：白名单内直接执行（或轻量确认后执行）。"""
    args = extract_args(intent, message)
    if intent == "modify_address" and "确认" not in message:
        # 中危操作演示：要求用户确认，避免误触发
        return f"【待确认】确认将收货地址修改为「{args.get('new_address')}」吗？回复“确认修改地址”继续。"
    result = registry.execute("客服Agent", intent, args)
    return f"【已完成】{result['result']}"


# ---------- 交互入口 ----------

def main() -> None:
    use_llm = "--llm" in sys.argv[1:]
    auto = "--auto" in sys.argv[1:]
    registry = build_registry()
    approvals = ApprovalService(auto_approve=auto)

    print("=" * 60)
    print("企业客服 Agent 演示（输入 exit 退出）")
    print(f"意图识别: {'LLM' if use_llm else '规则'} | 审批: {'自动放行' if auto else '人工'}")
    print(f"客服Agent 白名单: {sorted(AGENT_WHITELIST['客服Agent'])}")
    print("=" * 60)

    while True:
        try:
            message = input("\n你: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n再见。")
            break
        if message in ("exit", "quit"):
            print("再见。")
            break
        if not message:
            continue
        reply = run_agent(message, registry, approvals, use_llm=use_llm)
        print(f"Agent: {reply}")


if __name__ == "__main__":
    main()
