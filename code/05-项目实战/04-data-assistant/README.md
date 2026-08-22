# 项目 04 · AI 数据分析助手（配套代码）

> 完整讲解见 [项目04-AI数据分析助手.md](../../05-项目实战/项目04-AI数据分析助手.md)
> 本节提供可运行骨架：Schema RAG → NL2SQL → 规则校验 → 执行 → 图表

## 目录
```
04-data-assistant/
├── requirements.txt
├── src/
│   ├── schema_rag.py    # 表结构 + 口径字典入库与检索
│   ├── nl2sql.py        # SQL 生成 + 规则校验 + 错误重试
│   ├── executor.py      # ClickHouse 只读执行（超时/限行）
│   └── main.py          # FastAPI
├── frontend/            # 输入框 + ECharts 图表 + 口径引用
└── eval/
    └── evaluate.py      # 可执行率/结果正确率/口径引用率/安全拦截率
```

## 快速开始

```bash
pip install -r requirements.txt
python src/schema_rag.py --sync       # 从数仓元数据同步表结构+口径
uvicorn src.main:app --reload
# 前端打开：输入"华东区本月销售额环比" → 出图表 + 口径引用
```

## 安全铁律（本项目的核心亮点）
- ClickHouse 只读账号 + 白名单 + 超时熔断(30s) + 返回行数上限
- 危险 SQL 用**确定性规则**拦截（不依赖 LLM 判断）
- 敏感字段查询前脱敏，审计日志全链路

## 验收对照
- SQL 可执行率 ≥95%、结果正确率 ≥85%
- 口径引用率 ≥90%
- 危险 SQL 拦截 100%
