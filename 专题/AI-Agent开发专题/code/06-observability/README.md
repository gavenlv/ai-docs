# 06-observability · 工程化、生产部署与可观测性

第 06 章配套代码：配置管理、结构化日志、轻量 Trace / 指标，以及一个"可观测 Gateway"（第 01 章 gateway.py 的工程化增强版）与 Docker 部署方案。

## 目录结构

```
06-observability/
├── config.py              # 配置管理：环境变量 + Pydantic Settings 风格，Key 不落库
├── logger.py              # 结构化日志：JSON 行 + 敏感信息自动脱敏
├── trace.py               # 轻量 Trace：Span 树 + contextvars 上下文，输出 JSON 链路
├── metrics.py             # 指标：Counter / Histogram，导出 Prometheus 文本格式
├── gateway_observable.py  # 可观测 Gateway：Trace + 指标 + 限流 + 审计 + /metrics
├── Dockerfile             # python:3.11-slim + uvicorn 镜像
├── requirements.txt
└── README.md
```

> 依赖第 01 章 `code/01-llm-gateway/llm_client.py`（通过 `sys.path` 复用，仅需 `openai`）。

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"
$env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 备用，可选
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git；本目录所有日志自动脱敏。

## 运行方式

| 文件 | 命令 | 说明 |
|------|------|------|
| config.py | `python config.py` | 打印当前配置（不含密钥） |
| logger.py | `python logger.py` | 脱敏效果演示（**无需 Key**） |
| trace.py | `python trace.py` | 生成一次任务的 JSON 链路（**无需 Key**） |
| metrics.py | `python metrics.py` | 指标快照 + 分位数演示（**无需 Key**） |
| gateway_observable.py | `uvicorn gateway_observable:app --port 8000` | 启动可观测 Gateway |
| gateway_observable.py | `python gateway_observable.py` | 打印配置与指标快照（**无需 Key**） |

### 可观测 Gateway 接口

| 接口 | 说明 |
|------|------|
| `POST /v1/chat/completions` | OpenAI 兼容对话（非流式 + 流式），挂 Trace / 指标 / 限流 / 审计 |
| `GET /health` | 健康检查 |
| `GET /metrics` | Prometheus 文本格式指标 |
| `GET /traces/latest` | 最近一次请求的完整 Trace 链路 |

### 预期效果

- `logger.py`：输出多行 JSON，`alice@example.com` → `<EMAIL>`、`sk-xxx` → `<API_KEY>`、`Authorization: Bearer sk-xxx` → `<REDACTED>`；
- `trace.py`：输出一棵 Span 树（state → tool → llm → state），每条 span 有 `duration_ms`；
- 启动 Gateway 后调用 `/v1/chat/completions`，再访问 `/metrics` 能看到 `agent_http_requests_total`、`agent_http_duration_seconds_bucket` 等指标，访问 `/traces/latest` 能看到本次调用的链路；
- 连续快速请求超过 `AGENT_RATE_LIMIT_PER_MIN`（默认 60 次/分）会收到 `429` 与 `Retry-After` 头。

## Docker 部署

```powershell
# 构建上下文必须是 code/ 目录（要包含 01-llm-gateway）
cd code
docker build -f 06-observability/Dockerfile -t agent-gateway:0.1 .
docker run --rm -p 8000:8000 -e DEEPSEEK_API_KEY=sk-你的key agent-gateway:0.1
```

## 常见问题

- **缺少环境变量 DEEPSEEK_API_KEY**：先 `$env:DEEPSEEK_API_KEY = "sk-你的key"`；演示类脚本（logger/trace/metrics）无需 Key。
- **`sys.path` 找不到 llm_client**：请保持 `01-llm-gateway` 与 `06-observability` 在 `code/` 下同级（即保持本专题目录结构）。
- **流式响应没有 token 统计**：OpenAI 兼容的流式响应一般不携带 usage（或仅在最后一块），所以本 Gateway 对流式只记调用次数与耗时；生产可让客户端上报，或用带 `stream_options: {"include_usage": true}` 的厂商（部分支持）。
- **多 worker / 多实例限流失效**：`check_rate_limit` 是进程内存实现；多实例请改用 Redis 计数（如固定窗口 INCR + EXPIRE）。
- **`docker build` 报 COPY 路径不存在**：构建上下文必须切到 `code/` 目录，命令中的 `-f 06-observability/Dockerfile` 指向 Dockerfile 所在位置。
