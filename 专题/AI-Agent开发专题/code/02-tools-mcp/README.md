# 02-tools-mcp · 第 02 章：Function Calling、Tool Runtime 与 MCP

第 02 章配套代码。目录结构：

```
02-tools-mcp/
├── tools.py           # 装饰器式工具注册 + 自动 JSON Schema 生成（3 个示例工具）
├── tool_loop.py       # Function Calling 主循环：选工具→执行→回填→继续（最大轮次保护）
├── tool_runtime.py    # Tool Runtime：超时 / 异常 / 重试 / 并发 / 白名单 / 审计
├── mcp_server.py      # MCP Server（官方 mcp SDK / FastMCP）：时间 + 安全计算工具
├── mcp_client_demo.py # MCP Client：发现工具 → 调用工具
├── requirements.txt
└── README.md
```

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"   # 仅 tool_loop.py 需要
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 / 预期效果 |
|------|------|-----------------|
| tools.py | `python tools.py` | 无需 Key。打印已注册工具与自动生成的 JSON Schema，并示范调用一次 `get_weather` |
| tool_loop.py | `python tool_loop.py "北京今天天气怎么样？"` | 需 Key。模型选工具→执行→回填→继续，最终给出基于工具结果的回答；可加第二个参数改最大轮次 |
| tool_runtime.py | `python tool_runtime.py` | 无需 Key。演示并发执行 3 个工具、白名单拦截、异常处理与审计日志 |
| mcp_server.py | `python mcp_server.py` | 无需 Key。以 stdio 方式启动 MCP Server，等待 Client 连接 |
| mcp_client_demo.py | `python mcp_client_demo.py` | 无需 Key。自动拉起 mcp_server.py，列出工具并调用 `get_current_time` / `calculate` |

### tool_loop.py 预期输出（示例）

```text
============================================================
问题: 北京今天天气怎么样？用摄氏度报告。
============================================================
[round 1] 调用工具 get_weather({'city': '北京', 'unit': 'celsius'}) -> {"city": "北京", "temperature": 18, "unit": "celsius", "condition": "多云"}
北京今天多云，气温 18°C，出门建议带件外套。
```

### mcp_client_demo.py 预期输出（示例）

```text
MCP Server 暴露的工具:
  - get_current_time: 获取指定时区的当前时间。timezone 为 IANA 时区名，如 Asia/Shanghai、UTC。
  - calculate: 安全地计算数学表达式，例如 '(3+5)*2'。只允许数字、四则运算与括号。
call get_current_time: 2026-08-23 10:30:00 CST
call calculate('(3+5)*2'): 16
```

## 常见问题

- **tool_loop.py 报 `缺少环境变量 DEEPSEEK_API_KEY`**：先 `$env:DEEPSEEK_API_KEY = "sk-..."` 再运行。
- **tool_loop.py 报工具不存在 / 参数解析失败**：多为模型把参数名或 JSON 写错，tool_loop 会把错误回填给模型让它自愈；仍失败可换 `deepseek-reasoner` 或调低 temperature。
- **mcp_client_demo.py 卡住 / 无输出**：确认 `mcp>=1.2.0` 已安装（`pip show mcp`）；子进程以 `python mcp_server.py` 拉起，脚本路径需与运行目录一致。
- **MCP Server 被其他客户端（Claude Desktop / Cursor）使用**：`mcp.run()` 默认 stdio；若要用 SSE 传输，改为 `mcp.run(transport="sse")`。
- **eval 安全**：`calculate` 仅用于教学演示，靠"字符白名单 + 空 builtins"兜底；生产环境的代码执行类工具必须走独立沙箱（见章节 2.5 / 3.5）。
