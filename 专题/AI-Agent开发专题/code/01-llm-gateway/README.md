# 01-llm-gateway · 阶段一项目：LLM 统一模型调用服务

第 01 章配套代码。目录结构：

```
01-llm-gateway/
├── llm_client.py          # 多厂商统一调用封装（超时 + 退避重试 + 流式）
├── structured_output.py   # 结构化输出：JSON Mode + Pydantic 校验 + 错误反喂重试
├── streaming_demo.py      # FastAPI SSE 流式接口 + 客户端逐块消费
├── prompt_templates.py    # 可复用 System Prompt 模板库
├── gateway.py             # 阶段一项目：Gateway 服务（路由 / 降级 / 成本留痕）
├── requirements.txt
└── README.md
```

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"
$env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 可选（降级演示用）
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 |
|------|------|------|
| llm_client.py | `python llm_client.py` | 多厂商调用演示（切 `provider` 即可换模型） |
| structured_output.py | `python structured_output.py` | 结构化输出 + 校验纠错演示 |
| streaming_demo.py | `uvicorn streaming_demo:app --port 8000` | SSE 流式接口；另开终端跑 `python -c "from streaming_demo import consume; consume()"` 验证打字机效果 |
| gateway.py | `uvicorn gateway:app --port 8000` | 阶段一 Gateway 服务 |

### Gateway 验证命令

```powershell
# 健康检查
curl http://localhost:8000/health

# 非流式调用
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}"

# 流式调用
curl -N -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"讲个笑话\"}],\"stream\":true}"

# 结构化输出透传
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"这家店很棒\"}],\"response_format\":{\"type\":\"json_object\"}}"
```

非流式调用后，服务端日志会打印一行成本留痕：

```text
{"event": "chat", "provider": "deepseek", "model": "deepseek-chat", "latency_s": 0.85, "prompt_tokens": 10, "completion_tokens": 21, "total_tokens": 31}
```

## 常见问题

- **401 Unauthorized**：Key 未设置或错误，检查环境变量。
- **降级失败 500 缺 env**：`qwen` 未配置 `DASHSCOPE_API_KEY`，可临时把 `FALLBACK_PROVIDER` 改成已配置的厂商。
- **流式不逐块输出**：`StreamingResponse` 的生成器请保持**同步**（FastAPI 会放到线程池执行）。
