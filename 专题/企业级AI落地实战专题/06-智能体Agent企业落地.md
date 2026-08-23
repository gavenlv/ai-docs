# 第 06 章 · 智能体 Agent 的企业落地

> **本章目标**：把 Agent 从"Demo 玩具"变成"业务系统里可控、可兜底、可审计的一环"——掌握企业 Agent 场景盘点、与现有系统集成、权限与安全边界（最小权限/工具白名单）、人工兜底与审批机制、成本与评测，以及分阶段上线节奏。
> **本章产出**：一个带工具白名单、高危操作人工审批与人工兜底的客服 Agent 演示（主循环 + 工具注册 + 审批 + 工单集成），可直接对照改造到真实业务。
> **前置要求**：本专题自包含；建议先完成本专题 [04](04-企业级RAG落地实战.md) 章与 [05](05-AI编程落地与工程流程.md) 章；Agent 技术细节可回看 `专题/AI-Agent开发专题` 第 02 章（Function Calling）、第 03 章（Agent Loop）、第 06 章（工程化）。
> **预计时长**：5~7 天
> **配套代码**：`code/06-agent/`

---

## 1. 概念解析

### 1.1 企业 Agent 与"玩具 Agent"的差别

很多团队把"能对话、会调工具"的 Demo 直接当成"企业 Agent"，上线后翻车。差别不在模型，而在**工程属性**：

| 维度 | 个人/玩具 Agent | 企业 Agent |
|------|----------------|-----------|
| 可靠性 | 偶尔出错可接受 | 出错有业务后果，必须可控、可兜底 |
| 权限 | 一把梭，什么都能调 | 最小权限 + 工具白名单 + 按角色授权 |
| 兜底 | 错了就错了 | 人工兜底 + 高危操作审批（HITL） |
| 审计 | 无 | 全链路日志：谁、何时、调了什么、结果如何 |
| 成本 | 无所谓 | 有预算上限与单次/每日成本治理 |
| 评测 | 肉眼 | 评测集 + 上线门禁 + 持续监控 |
| 集成 | 独立沙盒 | 与审批流、工单、IM 等存量系统打通 |

> **一句话**：企业 Agent = LLM 能力 + **权限边界 + 人工兜底 + 审计 + 评测 + 上线流程**。本章代码就是这五个工程属性的最小落地。

### 1.2 企业 Agent 场景盘点

```mermaid
flowchart TD
    C["企业 Agent 四大场景"] --> S1["智能客服<br/>高频重复咨询自动化"]
    C --> S2["办公自动化<br/>审批/报表/日程/周报"]
    C --> S3["IT 运维助手<br/>故障诊断/变更辅助"]
    C --> S4["数据分析助手<br/>取数/报表/归因"]
```

| 场景 | 典型任务 | 价值点 | 落地难度 |
|------|---------|--------|---------|
| **智能客服** | 查订单、改地址、退换货指引、工单创建 | 高峰期分流、响应提速 | ★★★☆☆（工具多、话术敏感） |
| **办公自动化** | 周报生成、会议纪要、报销预审、日程协调 | 省人力、提一致率 | ★★☆☆☆（流程相对标准） |
| **IT 运维** | 日志排查、告警归因、变更影响分析、工单升级 | 缩短 MTTR | ★★★★☆（权限与误操作风险高） |
| **数据分析** | 自然语言取数、报表生成、异常归因 | 让非技术角色自助取数 | ★★★☆☆（数据权限是关键） |

> 这四个场景的共同点：**任务频次高、模式相对固定、有明确的工具接口、错误可兜底**。反例：一次性的、探索性的、无明确边界的任务，不适合先上 Agent。

### 1.3 生活化类比

把企业 Agent 想象成**新入职的员工**。入职流程长这样：

- **明确岗位职责**（场景边界）——不是"什么都干"，而是"只负责客服/只负责报表"；
- **开通最小权限**（权限边界）——客服员工只有查订单权限，没有删库权限；
- **高危操作需审批**（审批机制）——退款、投诉要主管签字；
- **出事有人兜底**（人工兜底）——处理不了的转给老员工；
- **试用期考核**（评测）——先小范围试用，达标再转正；
- **分阶段扩权**（上线节奏）——先只读，再低危，最后才放开高危操作。

企业 Agent 的落地过程，就是把这套"员工管理制度"数字化、自动化。**任何一步缺失，Agent 就会变成"权限无限、无人监管、出错没人管"的危险实习生**。

### 1.4 核心概念表

| 概念 | 说明 | 工程要点 |
|------|------|---------|
| **最小权限（Least Privilege）** | Agent 只拥有完成职责所需的最小权限 | 按角色授权，与"员工岗位"一一对应 |
| **工具白名单（Tool Whitelist）** | 每个 Agent 实例可调用的工具集合 | 白名单是代码级硬边界，不是提示词软约束 |
| **人工兜底（Fallback）** | 识别不了/超限/敏感场景转人工处理 | 客服场景"宁转人，不乱答" |
| **HITL（Human-in-the-Loop）** | 高危操作挂起，等人工审批后执行 | 审批是"0 误触发"的最后防线 |
| **审计日志** | 全量记录调用：谁、何时、工具、参数、结果 | 出事可追溯，合规可证明 |
| **评测集（Eval Set）** | 固定输入 + 期望行为的测试集合 | 上线门禁 + 回归保护，替代"肉眼" |
| **灰度/分阶段上线** | 受限用户 → 低危工具 → 高危工具 → 全量 | 每个阶段有明确退出条件 |
| **成本治理** | token 预算、单次成本上限、按角色分摊 | Agent 多轮调用成本是普通对话的数倍 |

---

## 2. 图解示意

### 2.1 企业 Agent 系统架构

```mermaid
flowchart TD
    U["用户<br/>Web / IM / 工单系统"] --> E["统一入口"]
    E --> A["Agent 编排层<br/>意图识别 + 主循环"]
    A --> R["工具注册中心<br/>白名单 + 鉴权 + 审计"]
    R --> T1["业务系统工具<br/>查订单 / 查库存"]
    R --> T2["数据工具<br/>查询 / 报表"]
    R --> T3["通信工具<br/>IM / 邮件 / 工单"]
    A --> H["人工兜底层<br/>审批 + 转人工"]
    H --> P["人工坐席 / 审批人"]
    R -.->|"全量调用<br/>写入"| L["审计日志"]
```

**逐步讲解**：

1. **统一入口**：Agent 不直接暴露给用户，而是藏在 Web 客服、IM 机器人、工单系统后面——用户感知的是"企业服务"，不是"AI 工具"；
2. **编排层**：意图识别决定走"Agent 自助处理 / 知识库检索 / 转人工"哪条路；主循环负责"选工具 → 执行 → 回填 → 继续"；
3. **工具注册中心**：所有工具在此登记、打标（低危/高危）、配置白名单与鉴权——**这是 Agent 唯一能碰真实世界的口子，也是安全边界所在**；
4. **人工兜底层**：高危操作挂起审批，识别失败转人工坐席，全程带上下文交接；
5. **审计日志**：每一次工具调用落日志，与业务系统（工单号、订单号）关联，可追溯、可合规。

### 2.2 高危操作人工审批流程

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Agent
    participant P as 审批人
    U->>A: 帮我给订单 10086 退款 500 元
    A->>A: 意图=退款，工具风险=high → 挂起
    A->>P: 推送审批请求（含上下文摘要与理由）
    P-->>A: 审批通过（或拒绝）
    A->>A: 通过 → 执行工具 + 写审计；拒绝 → 告知用户
    A-->>U: 退款已完成（附工单号）
```

**设计要点**：

- **触发条件要"宁可多审，不可漏审"**：涉及钱、权限、数据删除、对外发送的操作一律审批；判断用规则（工具风险等级）而非模型自觉；
- **审批要带上下文**：审批人看到的不是"是否允许调 refund 工具"，而是"给用户 XXX 的订单 10086 退款 500 元，原因：商品破损"——**摘要交接**决定审批效率；
- **审批要有时效**：超时未批按配置降级（转人工/拒绝），不能让用户无限等待。

### 2.3 分阶段上线节奏

```mermaid
flowchart LR
    F1["阶段1 内测<br/>受限用户 + 只读工具"] --> F2["阶段2 灰度<br/>低危工具 + 审批"]
    F2 --> F3["阶段3 试点<br/>高危工具 + 强审批"]
    F3 --> F4["阶段4 全量<br/>监控 + 评测门禁"]
```

| 阶段 | 用户范围 | 工具范围 | 通过条件（Gate） |
|------|---------|---------|-----------------|
| **1 内测** | 内部 10~20 人 | 只读（查订单/查知识库） | 意图准确率 ≥ 90%，无安全事故 |
| **2 灰度** | 5% 真实用户 | 低危（改地址等）+ 审批 | 解决率达标，转人工率 < 30% |
| **3 试点** | 20%~50% | 高危（退款/投诉）+ 强审批 | 0 误触发高危操作，成本在预算内 |
| **4 全量** | 100% | 全量 + 持续监控 | 评测门禁全绿 + 成本治理生效 |

> **关键**：每个阶段都有**明确的退出条件（Gate）**，不达标就停在该阶段回炉，而不是"试了没问题就冲全量"。分阶段上线本质上是一连串**可回退的实验**。

---

## 3. 实操案例

本节配套代码全部在 `code/06-agent/`，先看 `README.md`。四个文件由浅入深：工具注册与白名单 → 人工审批 → 客服 Agent 主循环 → 工单系统集成。

### 3.1 工具注册与白名单（tool_registry.py）

目标：工具登记 + 风险分级 + 白名单拦截 + 审计日志，四件事一个注册中心搞定。完整代码见 `code/06-agent/tool_registry.py`，核心如下：

```python
# code/06-agent/tool_registry.py（核心）
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

RISK_LOW, RISK_MEDIUM, RISK_HIGH = "low", "medium", "high"

@dataclass
class Tool:
    name: str
    description: str
    func: Callable
    risk: str = RISK_LOW          # low / medium / high
    needs_approval: bool = False  # 高危自动进审批

@dataclass
class AuditRecord:
    time: str
    agent: str
    tool: str
    arguments: Dict[str, Any]
    result: str
    approved_by: Optional[str] = None

class ToolRegistry:
    """工具注册中心：登记 / 白名单 / 审计。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, name, description, func, risk=RISK_LOW, needs_approval=False):
        if name in self._tools:
            raise ValueError(f"工具名重复: {name}")
        self._tools[name] = Tool(name, description, func, risk, needs_approval)
        return self._tools[name]

    def list_schemas(self):
        """转成 OpenAI Function Calling 需要的 tools 参数。"""
        return [{"type": "function",
                 "function": {"name": t.name, "description": t.description,
                              "parameters": {"type": "object", "properties": {}}}}
                for t in self._tools.values()]

    # ---- 白名单是代码级硬边界：不在此集合内，一律拒绝 ----
    def is_allowed(self, agent: str, tool_name: str) -> bool:
        whitelist = AGENT_WHITELIST.get(agent, set())
        return tool_name in whitelist

    def execute(self, agent: str, tool_name: str, arguments: Optional[Dict] = None,
                approved_by: Optional[str] = None) -> Dict[str, Any]:
        arguments = arguments or {}
        if not self.is_allowed(agent, tool_name):
            # 安全最佳实践：被拦截的调用也要审计（溯源与合规需要）
            self.audit_log.append(AuditRecord(datetime.now().isoformat(), agent,
                                              tool_name, arguments, "DENIED（白名单拦截）"))
            raise PermissionError(f"Agent[{agent}] 无权调用工具 {tool_name}（白名单拦截）")
        tool = self._tools[tool_name]
        result = tool.func(**arguments)     # 真实场景应走 Tool Runtime（超时/重试）
        self.audit_log.append(AuditRecord(datetime.now().isoformat(), agent,
                                          tool_name, arguments, str(result), approved_by))
        return {"ok": True, "result": result}
```

**为什么白名单用代码而非提示词**：提示词是"建议"，模型可能无视；白名单是"硬边界"，调用即抛 `PermissionError`。**Agent 越权问题只能用代码级白名单解决**。

### 3.2 高危操作人工审批（human_approval.py）

目标：高危工具挂起 → 推送审批 → 通过/拒绝/超时降级，四态闭环。完整代码见 `code/06-agent/human_approval.py`，核心如下：

```python
# code/06-agent/human_approval.py（核心）
from dataclasses import dataclass, field
from typing import Dict, List, Optional

@dataclass
class ApprovalRequest:
    rid: str
    agent: str
    tool: str
    arguments: Dict
    reason: str                # 给审批人看的业务上下文
    status: str = "pending"    # pending / approved / rejected / timeout

class ApprovalService:
    """人工审批服务：提交 → 审批 → 超时降级。demo 模式自动审批，真实模式控制台人工批。"""

    def __init__(self, auto_approve: bool = False, timeout_seconds: int = 60) -> None:
        self.auto_approve = auto_approve
        self.timeout_seconds = timeout_seconds
        self.requests: List[ApprovalRequest] = []

    def submit(self, agent: str, tool: str, arguments: Dict, reason: str) -> ApprovalRequest:
        req = ApprovalRequest(rid=f"REQ-{len(self.requests) + 1:04d}",
                              agent=agent, tool=tool, arguments=arguments, reason=reason)
        self.requests.append(req)
        if self.auto_approve:
            req.status = "approved"      # 教学演示：自动放行
        else:
            print(f"\n[审批请求] {req.rid} | {agent} 请求调用 {tool}")
            print(f"  理由: {reason}")
            choice = input("  审批（y 通过 / n 拒绝 / 回车超时）: ").strip().lower()
            req.status = "approved" if choice == "y" else ("rejected" if choice == "n" else "timeout")
        return req

    def is_approved(self, req: ApprovalRequest) -> bool:
        return req.status == "approved"
```

**为什么高危操作必须"挂起等审批"而不是"调用后再确认"**：先执行后确认，错误已经发生（钱已退、邮件已发）；先挂起后审批，错误被拦在动作之前。**审批是"0 误触发"承诺的唯一实现方式**。

### 3.3 客服 Agent 主循环（agent_enterprise.py）

目标：把"意图识别 → 白名单 → 高危审批 → 执行 → 兜底转人工"串成完整闭环。完整代码见 `code/06-agent/agent_enterprise.py`，核心如下：

```python
# code/06-agent/agent_enterprise.py（核心）
from tool_registry import ToolRegistry, RISK_HIGH, AGENT_WHITELIST
from human_approval import ApprovalService

def run_agent(message: str, registry: ToolRegistry, approvals: ApprovalService) -> str:
    """客服 Agent 主循环（规则版意图识别；生产环境可换 LLM 意图分类）。"""
    intent = detect_intent(message)              # 见完整代码：关键词 + 规则
    if intent == "unknown":
        return "【转人工】抱歉没太明白您的意思，已为您转接人工客服。"   # 人工兜底
    if intent in ("refund", "complaint"):
        return handle_high_risk(intent, message, registry, approvals)
    return handle_low_risk(intent, message, registry)

def handle_high_risk(intent, message, registry, approvals) -> str:
    """高危：挂起审批后再执行。审批不通过 → 礼貌拒绝并给替代方案。"""
    args = extract_args(intent, message)
    tool_name = "refund" if intent == "refund" else "create_ticket"
    req = approvals.submit(agent="客服Agent", tool=tool_name, arguments=args,
                           reason=f"用户请求：{message}")
    if not approvals.is_approved(req):
        return "【未执行】该操作未获得审批。您可以联系人工客服处理。"
    result = registry.execute("客服Agent", tool_name, args, approved_by=req.decided_by)
    return f"【已完成】{result['result']}（审批单号 {req.rid}）"

def handle_low_risk(intent, message, registry) -> str:
    """低危：白名单内直接执行。"""
    args = extract_args(intent, message)
    result = registry.execute("客服Agent", intent, args)
    return f"【已完成】{result['result']}"
```

**运行验证**（无需 Key）：

```powershell
python agent_enterprise.py
```

**预期输出**（演示会话节选，审批自动放行模式）：

```text
============================================================
企业客服 Agent 演示（输入 exit 退出；高风险操作会走审批）
============================================================
你: 查一下订单 10086 的物流
[工具] 客服Agent 调用 query_logistics 订单号=10086（low 风险，白名单放行）
Agent: 【已完成】订单 10086 当前状态：已发货，预计 2026-08-25 送达。

你: 我要退款，订单 10086，金额 500
[审批请求] REQ-0001 | 客服Agent 请求调用 refund
  理由: 用户请求：我要退款，订单 10086，金额 500
  审批（y 通过 / n 拒绝 / 回车超时）: y
[工具] 客服Agent 调用 refund 订单号=10086 金额=500（approved_by=审批人）
Agent: 【已完成】退款申请已受理：订单 10086 退款 500 元（审批单号 REQ-0001）。

你: 随便说点别的
Agent: 【转人工】抱歉没太明白您的意思，已为您转接人工客服。
```

**三个工程要点**：① 白名单是硬边界——即使意图识别正确，工具不在该 Agent 白名单内也会抛 `PermissionError`；② 高危操作"先挂起后执行"，审批不通过就不执行；③ **兜底是默认策略**——识别失败宁可转人工，绝不硬答（客服场景答错比转人工代价大得多）。

> **升级到 LLM 版**：把 `detect_intent` 换成 LLM 意图分类、把工具执行换成 Function Calling 主循环，就是完整的企业 Agent 了——`专题/AI-Agent开发专题` 第 02、03 章提供全部技术细节，本项目"项目02-领域客服智能体"有完整工程实现。

### 3.4 与工单系统集成（integration.py）

目标：演示 Agent 如何作为"业务系统的一环"工作——查不到答案就建工单，工单推动内部流转，审批通过才允许"投诉"类工单直达升级。完整代码见 `code/06-agent/integration.py`，核心如下：

```python
# code/06-agent/integration.py（核心）
from dataclasses import dataclass, field
from typing import Dict, List

@dataclass
class Ticket:
    tid: str
    title: str
    content: str
    priority: str          # low / medium / high
    status: str = "open"   # open / in_progress / resolved
    history: List[str] = field(default_factory=list)

class TicketSystem:
    """模拟企业工单系统（真实场景对接 ITSM/客服工单 API）。"""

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

# 演示：Agent 自助创建普通工单；投诉工单先过审批再创建并升级
def demo(registry, approvals) -> None:
    tickets = TicketSystem()
    # 场景 1：查不到答案 → 创建普通工单（低危，直接建）
    t1 = tickets.create_ticket("用户咨询发票抬头修改", "订单 10086 需改发票抬头", "low")
    # 场景 2：投诉 → 先审批后建单 + 升级
    req = approvals.submit(agent="客服Agent", tool="create_ticket",
                           arguments={"title": "投诉：物流破损", "priority": "high"},
                           reason="用户投诉包裹破损要求赔偿")
    if approvals.is_approved(req):
        t2 = tickets.create_ticket("投诉：物流破损", "包裹破损要求赔偿", "medium")
        tickets.escalate(t2.tid)
    print(tickets.tickets)
```

**运行验证**（无需 Key）：

```powershell
python integration.py
```

**预期输出**（节选）：

```text
========== 场景 1：普通咨询 → 直接创建工单 ==========
工单 TK-00001 已创建（来源：客服 Agent）| 优先级 low | 状态 open
历史: 已创建（来源：客服 Agent）

========== 场景 2：投诉 → 先审批后建单 + 升级 ==========
[审批请求] REQ-0001 | 客服Agent 请求调用 create_ticket
  理由: 用户投诉包裹破损要求赔偿
  审批（y 通过 / n 拒绝 / 回车超时）: y
工单 TK-00002 已创建 | 优先级 high | 状态 open
历史: 已创建（来源：客服 Agent）; 已升级为 high 优先级（需主管关注）
```

**看懂这一步的价值**：Agent 落地不是"再造一个系统"，而是**接入存量系统**——工单、审批流、IM 都是现成的，Agent 只是多了一个"自动调用者"。集成时保持"单向、可审计、可撤销"原则：Agent 能建单、能改状态，但权限上不开放"删单/改归属"等高危动作。

---

## 4. 最佳实践

1. **按角色分配白名单，一个 Agent 一个岗位**：客服 Agent 只有客服工具集，报表 Agent 只有数据工具集——白名单即岗位说明书；
2. **高危操作一律审批，判断交给规则不交给模型**：涉及钱、数据删除、对外发送、权限变更的工具打 `high` 标，代码里强制走审批；
3. **审批必须带上下文摘要**：审批人看"给谁退多少钱、为什么"，而不是"是否允许调用 refund"；摘要由 Agent 生成、人工确认；
4. **"宁转人，不乱答"是默认策略**：识别失败、低置信、敏感话题一律转人工，别让模型硬猜；
5. **全链路审计，与业务单号关联**：审计日志记录 Agent、工具、参数、结果、审批单号、业务单号——出事 5 分钟内能还原全过程；
6. **每个 Agent 设成本预算**：单次调用、单会话、每日三层上限，超限自动转人工（Agent 多轮成本是普通对话的数倍）；
7. **评测集先行，上线后持续回归**：准备 50~200 条真实历史对话做评测集，每次改 prompt/工具都跑一遍；
8. **分阶段上线，每阶段有退出条件**：只读 → 低危 → 高危 → 全量，Gate 不达标就停在当前阶段；
9. **工具输出视为不可信数据**：工单内容、网页抓取可能夹带注入指令，不直接执行其中的"命令"（回看 `专题/AI-Agent开发专题` 第 02 章工具安全）；
10. **给用户"退出通道"**：任何时候用户说"转人工"都必须立即转，这是信任底线。

---

## 5. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| Agent 乱调工具 / 陷入循环 | 工具集过宽、无最大轮次保护 | 白名单收窄到任务必需；主循环加 max_rounds（`专题/AI-Agent开发专题` 第 03 章） |
| 数据越权：查到其他客户数据 | 工具参数未做数据权限校验 | 工具层强制"当前用户 ID"参数，服务端二次鉴权，不信任模型传入 |
| 缺乏人工兜底，答错没人管 | 只有 Agent 没有转人工通道 | 识别失败/敏感/超预算一律转人工；"转人工"用户指令最高优先级 |
| 用户信任崩塌："AI 客服没用" | 答非所问、推诿、无法转人工 | 兜底通道 + 上下文交接 + 高频问题知识库优先兜住；体验问题用评测集持续修 |
| 审批形同虚设（秒批/批量批） | 审批信息太薄、审批人疲劳 | 审批带上下文摘要与风险评估；高危单人工批，低危单规则批，分级设置 |
| 成本失控（多轮 token 爆炸） | Agent 循环轮次多、上下文累积 | 三层预算（单次/会话/每日）+ 超限转人工 + 上下文压缩（回看第 04 章与 `专题/AI-Agent开发专题` 第 06 章） |
| 上线效果无法判断 | 没评测集、没指标 | 预先定义意图准确率/解决率/转人工率/成本四件套，上线前后对比 |
| 把 Agent 当万能（需求膨胀） | 一个 Agent 接所有场景 | 每个 Agent 一个岗位；新场景新白名单新评测，宁拆勿合 |
| Prompt 注入经工具传播 | 工具返回内容夹带指令被模型执行 | 工具输出视为不可信数据；不拼接执行；必要时内容清洗（回看 `专题/AI-Agent开发专题` 第 02 章） |
| 工具白名单过宽（图省事全放行） | 想减少开发量 | 白名单是安全边界不是便利开关；宁可多建几个小 Agent，也不给一个大权限 |

---

## 6. 适用与不适用场景

### Agent 适用
- **高频重复 + 模式相对固定**的任务（客服咨询、工单创建、报表生成）；
- **有明确工具接口**、结果可验证、出错可兜底的流程；
- **多系统协作**需要"理解 + 调用"而非纯规则拼接的场景；
- 已有存量系统（工单/审批/IM），Agent 作为"自动调用者"接入。

### Agent 不适用（重点）
| 不适用场景 | 为什么 | 替代方案 |
|-----------|--------|---------|
| **纯查询/单轮问答** | Agent 编排层是多余开销，多轮延迟与成本都不划算 | 直接 RAG 问答（本专题 [04](04-企业级RAG落地实战.md) 章）或检索接口 |
| **规则清晰可穷举**（如"订单金额≥1000 走 A 流程"） | 规则引擎更便宜、更快、100% 确定，Agent 反而引入不确定性 | 传统规则引擎 / 工作流编排 |
| **强合规审计**（金融交易、医疗决策、司法） | 需要确定性的决策链路与完全可控的权限，LLM 的不确定性不可接受 | 人工 + 确定性系统；LLM 仅作辅助建议并留痕 |
| **延迟敏感**（毫秒级响应） | Agent 多轮推理延迟 1~5s，且工具调用链越长越慢 | 规则/检索直出；或 Agent 预计算结果缓存 |
| **单次价值极低**（查个天气、问个时间） | Agent 的工程成本（权限/审计/兜底）远超收益 | 直接函数调用，不建 Agent |
| **无边界开放任务**（"帮我搞定公司运营"） | 权限无法收敛、评测无法定义、兜底无法设计 | 拆成有明确边界的小 Agent（一个岗位一个） |

**决策流程**：

```mermaid
flowchart TD
    A["这个任务要用 Agent 吗?"] --> B{"需要多轮/多工具协作?"}
    B -->|"否"| X["单轮查询：用 RAG 或检索接口<br/>规则清晰：用规则引擎"]
    B -->|"是"| C{"有明确边界与工具接口?"}
    C -->|"否"| Y["先拆边界<br/>一个 Agent 一个岗位"]
    C -->|"是"| D{"合规/延迟敏感?"}
    D -->|"是"| Y
    D -->|"否"| Z["上 Agent<br/>白名单+审批+兜底+评测+分阶段"]
```

> **一句话判断**：Agent 的价值 = 任务频次 × 协作复杂度 × 边界清晰度。频次低、边界糊、无工具接口的任务，先别上 Agent——**AI 不是银弹，规则引擎和人工往往更便宜可靠**。

---

## 7. 自测题与面试题

**动手自测**：

1. **在 `tool_registry.py` 里新增一个"查询客户积分"工具，并把它加到客服 Agent 的白名单，验证 `is_allowed` 拦截逻辑**
   **答案**：`registry.register("query_points", "查询客户积分（只读）", query_points, risk=RISK_LOW)`；在 `AGENT_WHITELIST["客服Agent"]` 中加入 `"query_points"`。未加白名单前调用会抛 `PermissionError`（白名单拦截），加入后正常执行——验证了"白名单是代码级硬边界"。
   【复习指引】回看本章"3.1 工具注册与白名单"。

2. **把 `human_approval.py` 的 `auto_approve` 改为 `False` 跑一遍 `agent_enterprise.py`，体验真实审批流程，并回答：审批通过与否对退款的影响路径是什么？**
   **答案**：`auto_approve=False` 时，退款请求会在控制台等待输入 y/n；输入 n（拒绝）时 `handle_high_risk` 返回"【未执行】该操作未获得审批……"——**审批被设计成"先于执行"的动作，拒绝即不执行**。这就是"0 误触发"的机制来源。
   【复习指引】回看本章"3.2 人工审批"与"3.3 主循环"。

3. **在 `agent_enterprise.py` 中故意把一个低危工具（如 `query_logistics`）从白名单移除，再跑会话，观察会发生什么**
   **答案**：即使意图识别正确（"查物流"），`registry.execute` 也会抛 `PermissionError`（白名单拦截）——**白名单独立于意图识别，是第二道防线**。生产环境应捕获该异常并转人工兜底，而不是让会话崩溃。
   【复习指引】回看本章"3.1 白名单"与"3.3 兜底"。

**面试延伸（企业 Agent 落地方向高频）**：

- **企业 Agent 和"会调工具的 AI Demo"本质区别是什么？**
  **答案**：五个工程属性：权限边界（最小权限+白名单）、人工兜底（转人工/审批）、审计（全链路留痕）、评测（评测集+门禁）、上线流程（分阶段+退出条件）。Demo 只解决了"能不能对话/调工具"，企业落地解决"出错后怎么办、谁负责、怎么证明合规"。没有这五件套的 Agent 不能上生产。
  【难度】中级　【考察点】工程认知　【复习指引】回看本章"1.1 差别对比"。

- **如何设计企业 Agent 的权限与安全边界？**
  **答案**：三层：①工具白名单（代码级硬边界，按角色/岗位配置，不在集合内一律拒绝）；②参数级数据权限（如强制携带当前用户 ID，服务端二次鉴权，防越权查他人数据）；③高危操作审批（打 high 标，先挂起后执行）+ 全量审计。原则：Agent 权限 = 岗位权限，白名单宁可窄不可宽。
  【难度】高级　【考察点】安全设计　【复习指引】回看本章"2.1 架构"与"3.1 白名单"。

- **什么时候该用 Agent，什么时候该用规则引擎 / 纯 RAG？**
  **答案**：需要多轮、多工具协作且有明确边界的任务用 Agent；纯查询/单轮问答用 RAG 或检索接口（编排层是多余开销）；规则清晰可穷举的流程用规则引擎（更便宜、更快、100% 确定）；强合规、延迟敏感场景不用 Agent。判断公式：价值 = 任务频次 × 协作复杂度 × 边界清晰度。
  【难度】中级　【考察点】场景判断　【复习指引】回看本章"6. 适用与不适用场景"。

- **如何设计 Agent 的人工兜底与审批机制，避免"审批形同虚设"和"体验被阻塞"？**
  **答案**：①分级：低危规则批、高危人工批、超限（金额/频次/成本）自动升级人工；②审批带上下文摘要（业务理由），降低审批人认知负担；③时效：审批超时按配置降级（转人工或拒绝），不让用户无限等待；④兜底优先：识别失败/低置信/用户要求转人工，立即转并带摘要交接；⑤指标：监控审批通过率、平均审批时长、转人工率，发现"秒批成习惯"就加大摘要信息量或收紧风险阈值。
  【难度】高级　【考察点】机制设计　【复习指引】回看本章"2.2 审批流程"与"4. 最佳实践"。

- **企业 Agent 上线前必须准备什么？描述分阶段上线方案。**
  **答案**：上线前四件套：评测集（50~200 条真实对话，定义意图准确率/解决率/转人工率/成本指标）、权限与白名单（按岗位收敛）、审计与监控（全链路日志+预算告警）、兜底通道（转人工+审批）。上线分四阶段：内测（内部 10~20 人，只读工具）→ 灰度（5% 用户，低危工具+审批）→ 试点（20%~50%，高危工具+强审批）→ 全量（监控+评测门禁），每阶段有退出条件，不达标停在当前阶段回炉。
  【难度】高级　【考察点】上线管理　【复习指引】回看本章"2.3 上线节奏"与"4. 最佳实践"。

---

## 8. 本章小结

- 企业 Agent = LLM 能力 + **权限边界 + 人工兜底 + 审计 + 评测 + 分阶段上线**，缺一不可；Demo 与生产的差距全在这五个工程属性上；
- **安全边界三层**：工具白名单（代码级硬边界）→ 参数级数据权限（防越权）→ 高危审批（先挂起后执行），全链路审计兜底；
- **兜底是默认策略**："宁转人，不乱答"；审批带上下文摘要、有时效降级；"转人工"用户指令优先级最高；
- **落地是接入而非重建**：工单、审批流、IM 都是存量系统，Agent 只是多了一个"受控的自动调用者"；
- **分阶段上线是一连串可回退的实验**：只读 → 低危 → 高危 → 全量，每阶段 Gate 达标才放行，成本与评测贯穿始终。

**进入下一章前，你应该能**：10 分钟内给一个新 Agent 配好白名单与高危审批；说清"审批为什么必须先于执行"；用代码演示"白名单拦截越权工具调用"；判断一个场景该用 Agent、RAG 还是规则引擎，并给出上线节奏。

下一章：[07-评测安全合规与持续运营.md](07-评测安全合规与持续运营.md) —— 把"上线了"变成"持续可量化、可监控、可合规地运营"，评测集、监控面板与合规清单三件套。
