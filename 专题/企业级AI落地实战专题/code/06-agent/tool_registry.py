# 专题/企业级AI落地实战专题/code/06-agent/tool_registry.py
"""工具注册中心：登记 + 风险分级 + 白名单拦截 + 审计日志。

用法：
    python tool_registry.py
（无需 API Key，纯本地演示：注册 5 个业务工具、打印 schema 与白名单、演示拦截与审计）

设计要点：
- 白名单是"代码级硬边界"：不在 Agent 白名单集合内的工具，调用即抛 PermissionError；
- 高危工具（needs_approval=True）在 agent_enterprise.py 中会先走人工审批再执行；
- 每次执行写一条 AuditRecord，与业务单号关联，可追溯、可合规。
"""
import json
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

RISK_LOW, RISK_MEDIUM, RISK_HIGH = "low", "medium", "high"

# 按角色（岗位）配置白名单：一个 Agent 一个岗位
AGENT_WHITELIST: Dict[str, set] = {
    "客服Agent": {"query_order", "query_logistics", "query_points",
                  "modify_address", "send_notice", "refund", "create_ticket"},
    "报表Agent": {"query_order", "query_points"},
}


@dataclass
class Tool:
    """一个已注册的工具。"""
    name: str
    description: str
    func: Callable
    risk: str = RISK_LOW          # low / medium / high
    needs_approval: bool = False  # high 风险自动进审批


@dataclass
class AuditRecord:
    """一次工具调用的审计记录。"""
    time: str
    agent: str
    tool: str
    arguments: Dict[str, Any]
    result: str
    approved_by: Optional[str] = None


class ToolRegistry:
    """工具注册中心：登记 / 白名单 / 审计三合一。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}
        self.audit_log: List[AuditRecord] = []

    def register(self, name: str, description: str, func: Callable,
                 risk: str = RISK_LOW, needs_approval: bool = False) -> Tool:
        if name in self._tools:
            raise ValueError(f"工具名重复: {name}")
        tool = Tool(name, description, func, risk, needs_approval)
        self._tools[name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"工具不存在: {name}")
        return self._tools[name]

    def list_schemas(self) -> List[Dict[str, Any]]:
        """转成 OpenAI Function Calling 需要的 tools 参数（真实 Agent 用）。"""
        schemas = []
        for t in self._tools.values():
            schemas.append({
                "type": "function",
                "function": {
                    "name": t.name,
                    "description": t.description,
                    "parameters": {"type": "object", "properties": {}},
                },
            })
        return schemas

    # ---- 白名单：代码级硬边界 ----
    def is_allowed(self, agent: str, tool_name: str) -> bool:
        whitelist = AGENT_WHITELIST.get(agent, set())
        return tool_name in whitelist

    def execute(self, agent: str, tool_name: str, arguments: Optional[Dict] = None,
                approved_by: Optional[str] = None) -> Dict[str, Any]:
        """执行工具（白名单检查 + 调用 + 审计）。真实场景应再叠加 Tool Runtime
        （超时/重试/并发），见 专题/AI-Agent开发专题 第 02 章。"""
        arguments = arguments or {}
        if not self.is_allowed(agent, tool_name):
            # 安全最佳实践：被拦截的调用也要审计（溯源与合规需要）
            self.audit_log.append(AuditRecord(
                time=datetime.now().isoformat(timespec="seconds"),
                agent=agent, tool=tool_name, arguments=arguments,
                result="DENIED（白名单拦截）"))
            raise PermissionError(f"Agent[{agent}] 无权调用工具 {tool_name}（白名单拦截）")
        tool = self.get(tool_name)
        result = tool.func(**arguments)
        self.audit_log.append(AuditRecord(
            time=datetime.now().isoformat(timespec="seconds"),
            agent=agent, tool=tool_name, arguments=arguments,
            result=str(result), approved_by=approved_by))
        return {"ok": True, "result": result}


# ---------- 示例业务工具（真实场景调用业务系统 API） ----------

def query_order(order_id: str) -> str:
    """查询订单状态（模拟数据）。"""
    table = {"10086": "已发货，预计 2026-08-25 送达",
             "10087": "待发货", "10088": "已完成"}
    status = table.get(order_id, "订单不存在")
    return json.dumps({"order_id": order_id, "status": status}, ensure_ascii=False)


def query_logistics(order_id: str) -> str:
    """查询物流轨迹（模拟数据）。"""
    return json.dumps({"order_id": order_id, "trace": ["已揽收", "运输中", "派送中"]},
                      ensure_ascii=False)


def query_points(customer_id: str) -> str:
    """查询客户积分（模拟数据）。"""
    return json.dumps({"customer_id": customer_id, "points": 1280}, ensure_ascii=False)


def modify_address(order_id: str, new_address: str) -> str:
    """修改收货地址（中危：影响履约，需确认后执行）。"""
    return json.dumps({"order_id": order_id, "new_address": new_address, "ok": True},
                      ensure_ascii=False)


def send_notice(customer_id: str, content: str) -> str:
    """给客户发送站内信（中危：对外发送）。"""
    return json.dumps({"customer_id": customer_id, "sent": True}, ensure_ascii=False)


def refund(order_id: str, amount: float) -> str:
    """发起退款（高危：涉及资金，必须人工审批）。"""
    return json.dumps({"order_id": order_id, "amount": amount, "refund_id": "RF-0001"},
                      ensure_ascii=False)


def create_ticket(title: str, content: str, priority: str = "low") -> str:
    """创建工单（中危：写入业务系统）。"""
    return json.dumps({"ticket_id": "TK-00001", "title": title,
                       "priority": priority}, ensure_ascii=False)


def build_registry() -> ToolRegistry:
    """构建带示例工具的注册中心（含风险分级）。"""
    registry = ToolRegistry()
    registry.register("query_order", "查询订单状态。当用户询问订单/物流状态时使用。",
                      query_order, risk=RISK_LOW)
    registry.register("query_logistics", "查询订单物流轨迹。", query_logistics, risk=RISK_LOW)
    registry.register("query_points", "查询客户积分（只读）。", query_points, risk=RISK_LOW)
    registry.register("modify_address", "修改订单收货地址（需用户确认）。",
                      modify_address, risk=RISK_MEDIUM)
    registry.register("send_notice", "给客户发送站内信。", send_notice, risk=RISK_MEDIUM)
    registry.register("refund", "发起退款（高危：涉及资金，必须人工审批）。",
                      refund, risk=RISK_HIGH, needs_approval=True)
    registry.register("create_ticket", "在工单系统创建工单。",
                      create_ticket, risk=RISK_MEDIUM)
    return registry


if __name__ == "__main__":
    registry = build_registry()

    print("已注册工具:", list(registry._tools.keys()))
    print("\n各 Agent 白名单:")
    for agent, tools in AGENT_WHITELIST.items():
        print(f"  {agent}: {sorted(tools)}")

    print("\n== 1) 白名单内执行 ==")
    r = registry.execute("客服Agent", "query_order", {"order_id": "10086"})
    print("  客服Agent 调 query_order ->", r)

    print("\n== 2) 白名单拦截（越权） ==")
    try:
        # 报表Agent 没有 refund 权限
        registry.execute("报表Agent", "refund", {"order_id": "10086", "amount": 500})
    except PermissionError as e:
        print(f"  拦截成功: {e}")

    print("\n== 3) 审计日志（全部 2 条，含被拦截的 1 条） ==")
    for rec in registry.audit_log:
        print(f"  {rec.time} | {rec.agent} | {rec.tool} | {rec.arguments} | {rec.result}")

    print("\n== 4) Function Calling schema（节选） ==")
    print("  ", json.dumps(registry.list_schemas()[0], ensure_ascii=False))
