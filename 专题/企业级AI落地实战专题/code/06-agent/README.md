# 06-agent · 第 06 章：智能体 Agent 的企业落地

第 06 章配套代码。目录结构：

```
06-agent/
├── tool_registry.py     # 工具注册中心：登记 + 风险分级 + 白名单拦截 + 审计日志
├── human_approval.py    # 高危操作人工审批（HITL）：提交 -> 审批 -> 超时降级
├── agent_enterprise.py  # 客服 Agent 主循环：意图识别 + 白名单 + 审批 + 人工兜底
├── integration.py       # 与工单系统集成演示：建单 / 审批联动 / 升级 / 审计留痕
├── requirements.txt     # 仅 --llm 模式需要（openai SDK）
└── README.md
```

## 环境准备

```powershell
# 仅 agent_enterprise.py 的 --llm 模式需要
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"   # --llm 模式需要
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 / 预期效果 |
|------|------|-----------------|
| tool_registry.py | `python tool_registry.py` | 无需 Key。打印已注册工具、各 Agent 白名单；演示白名单内执行、越权拦截（PermissionError）与审计日志 |
| human_approval.py | `python human_approval.py` | 无需 Key。演示审批状态流转：approved + summary（自动放行模式） |
| agent_enterprise.py | `python agent_enterprise.py` | 无需 Key。交互式客服 Agent：低危直接执行、高危先审批、识别失败转人工 |
| agent_enterprise.py | `python agent_enterprise.py --auto` | 审批自动放行，免手动输入，适合自动化演示 |
| agent_enterprise.py | `python agent_enterprise.py --llm` | 需 Key。意图识别换 LLM 分类（对比规则版） |
| integration.py | `python integration.py` | 无需 Key。演示 Agent 创建工单、投诉审批联动、升级、审计留痕 |

### agent_enterprise.py 预期输出（节选，人工审批模式）

```text
============================================================
企业客服 Agent 演示（输入 exit 退出）
意图识别: 规则 | 审批: 人工
客服Agent 白名单: {'create_ticket', 'modify_address', 'query_logistics', ...}
============================================================

你: 查一下订单 10086 的物流
Agent: 【已完成】{"order_id": "10086", "trace": ["已揽收", "运输中", "派送中"]}

你: 我要退款，订单 10086，金额 500
[审批请求] REQ-0001 | 客服Agent 请求调用工具 refund
  参数: {'order_id': '10086', 'amount': 500.0}
  理由: 用户请求：我要退款，订单 10086，金额 500
  审批（y 通过 / n 拒绝 / 回车超时）: y
Agent: 【已完成】{"order_id": "10086", "amount": 500.0, "refund_id": "RF-0001"}（审批单号 REQ-0001）

你: 随便说点别的
Agent: 【转人工】抱歉没太明白您的意思，已为您转接人工客服。
```

### tool_registry.py 预期输出（节选）

```text
== 2) 白名单拦截（越权） ==
  拦截成功: Agent[报表Agent] 无权调用工具 refund（白名单拦截）
```

## 常见问题

- **agent_enterprise.py 卡在审批输入**：这是人工审批的正常行为；想跳过手动输入用 `--auto` 模式（教学演示用，真实场景高危操作必须人工批）。
- **`--llm` 报 `缺少环境变量 DEEPSEEK_API_KEY`**：先 `$env:DEEPSEEK_API_KEY = "sk-..."` 再运行；不带 `--llm` 完全不需要 Key。
- **越权调用没有报错**：确认调用走的是 `registry.execute()`（内部做白名单检查）；直接调工具函数会绕过白名单——生产环境所有工具必须经注册中心执行。
- **审批超时/拒绝后没有执行**：这是设计行为——`is_approved()` 只有 approved 才返回 True，rejected/timeout 一律视为未批准（"0 误触发"）。
- **modify_address 提示"待确认"**：中危操作要求用户显式确认（回复含"确认"二字），防误触发；这是"轻量确认"与"高危审批"的分级演示。
