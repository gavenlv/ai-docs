# 专题/企业级AI落地实战专题/code/06-agent/integration.py
"""Agent 与工单系统集成演示。

用法：
    python integration.py
（无需 API Key：演示 Agent 作为业务系统的一环，创建工单 + 审批联动 + 升级）

设计要点：
- Agent 落地是"接入存量系统"而非"再造一个系统"：工单/审批流/IM 都是现成的，
  Agent 只是多了一个"受控的自动调用者"；
- 集成保持"单向、可审计、可撤销"：Agent 能建单、能改状态，但不开放
  "删单 / 改归属"等高危动作；
- 投诉类工单先过人工审批，再创建并升级为 high 优先级。
"""
from dataclasses import dataclass, field
from typing import List

from tool_registry import ToolRegistry, build_registry
from human_approval import ApprovalService


@dataclass
class Ticket:
    """工单（模拟企业工单系统实体；真实场景对接 ITSM / 客服工单 API）。"""
    tid: str
    title: str
    content: str
    priority: str          # low / medium / high
    status: str = "open"   # open / in_progress / resolved
    history: List[str] = field(default_factory=list)


class TicketSystem:
    """模拟工单系统：创建 / 状态流转 / 升级。"""

    def __init__(self) -> None:
        self.tickets: List[Ticket] = []

    def create_ticket(self, title: str, content: str, priority: str = "low") -> Ticket:
        t = Ticket(tid=f"TK-{len(self.tickets) + 1:05d}", title=title,
                   content=content, priority=priority)
        t.history.append("已创建（来源：客服 Agent）")
        self.tickets.append(t)
        return t

    def update_status(self, tid: str, status: str) -> Ticket:
        t = self._get(tid)
        t.status = status
        t.history.append(f"状态变更 -> {status}")
        return t

    def escalate(self, tid: str) -> Ticket:
        """升级：投诉/高危工单直达主管（演示与审批联动的落点）。"""
        t = self._get(tid)
        t.priority = "high"
        t.history.append("已升级为 high 优先级（需主管关注）")
        return t

    def _get(self, tid: str) -> Ticket:
        for t in self.tickets:
            if t.tid == tid:
                return t
        raise KeyError(f"工单不存在: {tid}")

    def show(self, t: Ticket) -> None:
        print(f"工单 {t.tid} 已创建 | 优先级 {t.priority} | 状态 {t.status}")
        print("历史: " + "; ".join(t.history))


def demo() -> None:
    registry: ToolRegistry = build_registry()
    approvals = ApprovalService(auto_approve=True)   # 演示用自动放行
    tickets = TicketSystem()

    print("=" * 60)
    print("场景 1：普通咨询 -> Agent 直接创建工单（低危，白名单放行）")
    print("=" * 60)
    t1 = tickets.create_ticket("用户咨询发票抬头修改", "订单 10086 需修改发票抬头", "low")
    tickets.show(t1)
    # 状态流转：工单被客服跟进
    t1 = tickets.update_status(t1.tid, "in_progress")
    print("跟进: " + t1.history[-1])
    # 走注册中心调用（白名单 + 审计）：通知用户工单已创建
    notice = registry.execute("客服Agent", "send_notice",
                              {"customer_id": "C001", "content": f"您的工单 {t1.tid} 已创建并跟进中"})
    print(f"通知用户: {notice['result']}（已写入审计日志）")

    print("\n" + "=" * 60)
    print("场景 2：投诉 -> 先人工审批，再创建工单并升级")
    print("=" * 60)
    req = approvals.submit(agent="客服Agent", tool="create_ticket",
                           arguments={"title": "投诉：物流破损", "priority": "high"},
                           reason="用户投诉包裹破损，要求赔偿")
    if approvals.is_approved(req):
        t2 = tickets.create_ticket("投诉：物流破损", "包裹破损要求赔偿", "medium")
        tickets.escalate(t2.tid)
        tickets.show(t2)
    else:
        print("投诉工单未获审批，转人工坐席线下处理。")

    print("\n" + "=" * 60)
    print("场景 3：审计留痕（工具调用与审批记录均可追溯）")
    print("=" * 60)
    if registry.audit_log:
        for rec in registry.audit_log:
            print(f"  [工具] {rec.time} | {rec.agent} | {rec.tool} | {rec.arguments} | {rec.result}")
    else:
        print("  [工具] 本次演示无注册中心工具调用")
    for req in approvals.requests:
        print(f"  [审批] {req.rid} | {req.tool} | {req.status} | 审批人={req.decided_by}")


if __name__ == "__main__":
    demo()
