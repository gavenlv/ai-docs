# 专题/企业级AI落地实战专题/code/06-agent/human_approval.py
"""高危操作人工审批服务（HITL：Human-in-the-Loop）。

用法：
    python human_approval.py
（无需 API Key：演示 提交 -> 审批 -> 超时 三种状态流转）

设计要点：
- 高危操作"先挂起后执行"：审批被设计成先于工具调用的动作，拒绝即不执行；
- 审批带"业务上下文摘要"（reason），降低审批人认知负担；
- 支持自动放行（教学演示）与控制台人工审批（真实流程的最小形态）。
"""
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class ApprovalRequest:
    """一次审批请求。status: pending / approved / rejected / timeout。"""
    rid: str
    agent: str
    tool: str
    arguments: Dict
    reason: str                # 给审批人看的业务上下文摘要
    status: str = "pending"
    decided_by: Optional[str] = None


class ApprovalService:
    """审批服务：提交 -> 审批（自动/人工）-> 状态流转。"""

    def __init__(self, auto_approve: bool = False, timeout_seconds: int = 60) -> None:
        self.auto_approve = auto_approve
        self.timeout_seconds = timeout_seconds
        self.requests: List[ApprovalRequest] = []

    def submit(self, agent: str, tool: str, arguments: Dict, reason: str) -> ApprovalRequest:
        """提交审批请求。返回请求对象，调用方用 is_approved() 判断结果。"""
        req = ApprovalRequest(rid=f"REQ-{len(self.requests) + 1:04d}",
                              agent=agent, tool=tool, arguments=arguments, reason=reason)
        self.requests.append(req)

        if self.auto_approve:
            # 教学演示：自动放行（真实场景绝不应自动放行高危操作）
            req.status = "approved"
            req.decided_by = "auto"
        else:
            print(f"\n[审批请求] {req.rid} | {agent} 请求调用工具 {tool}")
            print(f"  参数: {arguments}")
            print(f"  理由: {reason}")
            choice = input("  审批（y 通过 / n 拒绝 / 回车超时）: ").strip().lower()
            if choice == "y":
                req.status, req.decided_by = "approved", "审批人"
            elif choice == "n":
                req.status, req.decided_by = "rejected", "审批人"
            else:
                req.status = "timeout"   # 超时按"未批准"处理，调用方降级
        return req

    def is_approved(self, req: ApprovalRequest) -> bool:
        """只有明确 approved 才算通过；rejected / timeout 一律视为未批准。"""
        return req.status == "approved"

    def summary(self) -> str:
        lines = [f"共 {len(self.requests)} 条审批记录："]
        for req in self.requests:
            lines.append(f"  {req.rid} | {req.tool} | {req.status} | 审批人={req.decided_by}")
        return "\n".join(lines)


if __name__ == "__main__":
    service = ApprovalService(auto_approve=True)   # 演示用自动放行，避免阻塞

    r1 = service.submit("客服Agent", "refund",
                        {"order_id": "10086", "amount": 500},
                        "用户申请退款：订单 10086，商品破损，金额 500 元")
    print(f"提交: {r1.rid} -> {r1.status}，is_approved = {service.is_approved(r1)}")

    r2 = service.submit("客服Agent", "modify_address",
                        {"order_id": "10087", "new_address": "上海市浦东新区 XX 路 1 号"},
                        "用户修改收货地址")
    print(f"提交: {r2.rid} -> {r2.status}，is_approved = {service.is_approved(r2)}")

    print("\n" + service.summary())
    print("\n关键认知：审批先于执行，rejected/timeout 一律不执行——这是'0 误触发'的机制来源。")
