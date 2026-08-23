# 07-final-project · 企业知识助手 Agent（第 07 章综合项目）

把前 6 章能力串成完整闭环：**检索 → 生成 → 工具循环 → 记忆更新**，
并附评估门禁、观测与容器化部署，可直接作为简历项目。

## 目录结构

```
07-final-project/
├── tools.py          # 知识库 + 检索工具（复用 02 章注册表 / 04 章轻量向量）
├── memory.py         # 会话记忆封装（短期滚动窗口 + 长期向量记忆库，04 章）
├── monitoring.py     # Trace + Metrics 观测（06 章思路，内置轻量实现）
├── agent.py          # 编排核心：检索→生成→工具循环→记忆更新（03 章状态机）
├── app.py            # FastAPI 入口：/chat /chat/stream /health /metrics /eval
├── eval_runner.py    # 评估门禁（复用 05 章 Judge / EvalCase）
├── Dockerfile        # 容器化部署（python:3.11-slim + uvicorn）
├── requirements.txt
├── README.md
└── data/             # 运行时生成：记忆 JSON / 状态机 JSON（自动创建）
```

## 环境准备

```powershell
# 1) 安装依赖（本目录）
pip install -r requirements.txt

# 2) 设置 API Key（DeepSeek，OpenAI 兼容）
$env:DEEPSEEK_API_KEY = "sk-你的key"
```

> 复用说明：`agent.py` 通过 `sys.path` 引入前 6 章模块
> （01 llm_client、02 tool_runtime、03 state_machine、04 context_budget、
> 05 judge/eval_set）。本目录代码与 `02-tools-mcp/tools.py` 同名，
> 已在 `tools.py` 中用 importlib 以别名加载第 02 章模块规避冲突。

## 运行命令与预期效果

| 命令 | 预期效果 |
|------|---------|
| `python tools.py` | 打印已注册工具（4 个）与一次知识库检索演示（无需 Key） |
| `python memory.py` | 打印会话记忆统计与 System 附加记忆（无需 Key） |
| `python monitoring.py` | 打印一条 demo trace 与 metrics 快照（无需 Key） |
| `python agent.py "公司年假政策是怎样的？"` | 调用 Agent 回答并打印来源/工具调用/trace_id（需 Key） |
| `python agent.py --stream "远程办公网络要求是什么？"` | 流式逐字打印答案 |
| `python eval_runner.py --mock` | 离线跑 7 条评估用例 → 成功率与门禁 PASS/FAIL（无需 Key） |
| `python eval_runner.py --limit 4` | 真实调用 Agent + LLM-as-a-Judge 打分（需 Key，省钱） |
| `uvicorn app:app --port 8000` | 启动服务（需先 `cd 专题/AI-Agent开发专题/code/07-final-project`；无 Key 也能起，/chat 会返回 503 提示） |

服务接口（curl 示例）：

```powershell
curl http://localhost:8000/health
curl -X POST http://localhost:8000/chat -H "Content-Type: application/json" `
  -d '{"session_id":"u-001","message":"公司年假政策是怎样的？"}'
curl -N -X POST http://localhost:8000/chat/stream -H "Content-Type: application/json" `
  -d '{"session_id":"u-001","message":"远程办公网络要求是什么？"}'
curl http://localhost:8000/metrics
curl -X POST http://localhost:8000/eval -H "Content-Type: application/json" -d '{"mock":true}'
```

## Docker 部署

```powershell
# 构建上下文必须是 code/ 根（否则无法复用前 6 章代码）
docker build -f code/07-final-project/Dockerfile -t knowledge-agent code/
docker run -p 8000:8000 -e DEEPSEEK_API_KEY=sk-你的key knowledge-agent
```

## 常见问题

| 问题 | 解决 |
|------|------|
| `缺少环境变量 DEEPSEEK_API_KEY` | 先 `$env:DEEPSEEK_API_KEY=...`；评估门禁用 `--mock` 可离线 |
| 检索命中差 | 知识库文档较短时 n-gram 相似度会偏低，可调 `KB.search` 的 top_k 或换 embeddings（见 04 章） |
| 流式无输出 | 确认用 `curl -N` 或流式客户端；SSE 是 `data:` 行格式 |
| Docker 里报找不到 01~06 模块 | 构建上下文必须指向 `code/` 根（见 Dockerfile 注释） |
