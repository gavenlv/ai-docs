# 项目 02 · 领域客服智能体（配套代码）

> 完整讲解见 [项目02-领域客服智能体.md](../../05-项目实战/项目02-领域客服智能体.md)
> 本节提供可运行骨架：LangGraph 人工接管 + 工具层 + 兜底

## 目录
```
02-customer-agent/
├── requirements.txt
├── src/
│   ├── agent.py      # LangGraph 图（意图→工具/人工接管/兜底）
│   ├── tools.py      # 工具注册表（危险分级 + 确认开关）
│   ├── memory.py     # 窗口 + 摘要记忆
│   └── main.py       # FastAPI（SSE 流式）
└── eval/
    └── evaluate.py   # 意图准确率/任务成功率/高危误触发
```

## 快速开始

```bash
pip install -r requirements.txt
uvicorn src.main:app --reload
# 高危动作（改地址）会触发 interrupt，通过 /approve 接口确认
```

## 里程碑验收对照
- M1：`agent.py` 高危动作 interrupt 暂停/恢复闭环
- M2：查单/改地址主流程跑通，改地址必须先确认
- M3：兜底转人工 + 摘要交接生效

## 安全铁律
- 高危动作（退款/改地址/发券）一律 interrupt 人工确认
- 工具调用写审计日志（谁/何时/参数）
- 意图置信低 → 转人工，不硬答
