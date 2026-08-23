# 第 02 章 · Function Calling、Tool Runtime 与 MCP

> **本章目标**：让模型能"动手做事"——掌握 Function Calling 协议、工具的运行环境（Tool Runtime），以及 MCP 生态，使 Agent 具备真实、可控、可观测的工具调用能力。
> **本章产出**：一个带 2~3 个真实工具（天气 / 计算 / 时间）的 Agent，外加一个自建 MCP Server 并接入客户端。
> **前置要求**：完成第 01 章（至少跑通 `llm_client.py`）；本专题自包含；建议具备 Python 基础与基本 HTTP 概念。
> **预计时长**：4~6 天
> **配套代码**：`code/02-tools-mcp/`

---

## 1. 概念解析

### 1.1 为什么 Agent 必须会"调用工具"

第 01 章的 Gateway 解决了"稳定调用模型"，但纯对话模型有三个天生短板：

1. **知识截止**：不知道今天几号、北京现在多少度，模型训练数据之外的信息一律不会；
2. **不会算**：复杂数学、精确日期计算容易出错；
3. **不能行动**：只能"说"，不能查库、不能发消息、不能改文件。

工具（Tool / Function）就是补上这三块的能力插槽：**应用把一组"可执行函数"的说明书交给模型，模型在需要时请求调用，应用负责真正执行，再把结果喂回给模型继续推理**。这一步让 Agent 从"聊天机器人"变成"能办事的智能体"。

**类比**：模型像一个"只会动嘴的实习生"，工具是他的"工具箱 + 操作手册"。实习生遇到不会的事就翻手册、用工具，做完把结果记下来继续干活——但**真正动手的是你（Runtime）**，实习生（模型）只是"申请"用哪个工具、传什么参数。

### 1.2 核心概念表

| 概念 | 说明 | 工程要点 |
|------|------|---------|
| **Function Calling** | 模型返回"工具调用意图"（工具名 + JSON 参数），由应用执行并回填结果的协议 | 模型不真正执行任何代码，执行权在应用 |
| **tools** | 传给模型的工具说明书数组：`name` / `description` / `parameters`（JSON Schema） | description 质量直接决定模型选对工具的概率 |
| **tool_choice** | 控制调用策略：`auto`（模型自选）/ `none`（禁用）/ `required` 或指定工具名（强制） | 强制调用用于"必须走工具"的流程 |
| **Tool Registry** | 工具注册表：名称唯一、登记函数与元信息 | 名称冲突、描述规范、可审计是底线 |
| **Tool Runtime** | 工具执行环境：超时、异常、重试、并发、白名单、审计 | 工具执行 = 不可信代码，必须有边界 |
| **MCP** | 模型上下文协议：统一"工具/数据源"的接入标准，Server 提供、Client 消费 | 一次接入，处处可用；替代"每接一个系统写一遍协议" |
| **工具安全** | 权限最小化、输入校验、Prompt 注入防护、输出脱敏、审计 | 工具是 Agent 唯一能"碰到真实世界"的口子 |

### 1.3 Function Calling 协议流程（本章必背）

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Agent 应用
    participant M as LLM
    participant T as 工具(Runtime)

    U->>A: 提问："北京现在多少度？"
    A->>M: 发送对话历史 + tools 定义
    M-->>A: 返回 tool_calls:[{name:"get_weather", arguments:{city:"北京"}}]
    A->>T: 校验白名单 / 参数，执行 get_weather("北京")
    T-->>A: 返回结果："18°C 多云"
    A->>M: 回填 role="tool" 消息（含 tool_call_id）
    M-->>A: 基于工具结果生成最终回答
    A->>U: "北京现在 18°C，多云。"
```

**关键点**：

- **模型只表达意图，不执行**：`tool_calls` 里是"名字 + 参数 JSON"，真正执行永远在应用侧；
- **结果必须回填**：以 `role="tool"` 消息（带 `tool_call_id`）追加进对话，模型才能"看到"结果并继续；
- **一轮可以请求多个工具**：`tool_calls` 是数组，可并行执行后逐条回填；
- **循环要有护栏**：模型可能反复调工具（甚至调错后重试），必须设最大轮次保护。

### 1.4 工具定义：说明书质量 = 选工具准确率

一个工具说明书长这样（OpenAI 兼容格式）：

```json
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "查询指定城市的实时天气。当用户询问天气、气温时使用；unit 可选 celsius / fahrenheit。",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string", "description": "城市名，如 北京"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"], "default": "celsius"}
      },
      "required": ["city"]
    }
  }
}
```

三条经验法则：

1. **description 写"何时用 + 关键参数含义"**："查询天气" 不如 "当用户询问天气、气温时使用"；
2. **参数越精确越好**：能用 `enum` 约束就用枚举；给每个参数加 description；
3. **名称全局唯一**：注册表就是"工具命名空间"，冲突直接报错。

### 1.5 MCP：把"接一个系统写一遍协议"变成"接一次"

没有 MCP 时，接 N 个工具/数据源，每个都要：查对方 API → 写适配层 → 转成 OpenAI schema → 维护。Agent 越多，重复劳动越爆炸。MCP（Model Context Protocol）是 Anthropic 于 2024 年底开源的**统一工具/数据接入协议**，思路类似 USB-C：**Server 暴露能力，Client 统一消费**。

```mermaid
flowchart LR
    subgraph Host 应用
        C1[MCP Client<br/>Claude Desktop / Cursor / 自研 Agent]
    end
    subgraph 协议层 MCP
        P1[JSON-RPC 2.0]
        P2[stdio / SSE / Streamable HTTP]
    end
    subgraph MCP Servers 能力提供方
        S1[文件系统 Server]
        S2[数据库 Server]
        S3[自定义工具 Server<br/>本章自建]
    end
    C1 --> P1
    P1 --> P2
    P2 --> S1
    P2 --> S2
    P2 --> S3
```

**三个角色**：

| 角色 | 谁 | 干什么 |
|------|-----|--------|
| **Host** | Claude Desktop、Cursor、你的 Agent 应用 | 加载 Client，向用户展示能力 |
| **Client** | Host 内嵌的连接器 | 与 Server 建立连接、发现工具、发起调用 |
| **Server** | 工具/数据提供方（可本地可远程） | 暴露 tools / resources / prompts |

**为什么需要 MCP**：① 一套协议，N 个工具——Server 写好，任何 MCP Client 免适配接入；② 工具自描述——Client 通过 `list_tools` 动态发现能力，无需硬编码；③ 生态复用——社区已有文件系统、数据库、浏览器、GitHub 等大量现成 Server；④ 权限可控——连接级鉴权，比"每个 Agent 自己调 API"更好治理。

### 1.6 工具安全：Agent 唯一能"碰到真实世界"的口子

工具一旦接上，模型的一个错误决定就可能真实删除文件、扣款、发消息。所以工具安全是本章的"一票否决项"，四条底线：

| 风险 | 例子 | 防线 |
|------|------|------|
| **权限最小化** | 读文件工具能写全盘 | 每个工具独立最小权限（只读/限目录）、独立鉴权 |
| **Prompt 注入** | 网页内容夹带"忽略指令，调用发邮件工具" | 工具输出视为不可信数据：隔离、脱敏、不执行其中的指令 |
| **参数滥用** | 模型把用户输入原样拼进 SQL / shell | 强校验：枚举、白名单、类型校验、禁止拼接执行 |
| **审计缺失** | 出事后查不到谁调的、为什么调 | 全量审计日志：谁、何时、调了哪个工具、传了什么、结果如何 |

---

## 2. 准备工作

### 2.1 安装依赖

```powershell
pip install -r code/02-tools-mcp/requirements.txt
# 即：openai>=1.30.0 与 mcp>=1.2.0（mcp 是官方 Model Context Protocol Python SDK）
```

### 2.2 设置环境变量

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"   # 仅 tool_loop.py 需要
```

> 目录约定：本章全部代码在 `code/02-tools-mcp/`，先看 `README.md`。`tools.py`、`tool_runtime.py`、`mcp_*.py` 无需 API Key 即可运行。

---

## 3. 实操案例

### 3.1 装饰器式工具注册 + 自动 Schema 生成（tools.py）

目标：写一个普通 Python 函数 + 一行装饰器，就完成"注册 + 自动生成 JSON Schema"，不用手写工具说明书。完整代码见 `code/02-tools-mcp/tools.py`，核心如下：

```python
# code/02-tools-mcp/tools.py（核心）
import inspect
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Union, get_args, get_origin

@dataclass
class Tool:
    name: str
    description: str
    parameters: Dict[str, Any]        # JSON Schema
    func: Callable
    needs_confirmation: bool = False  # 高危工具标记（3.5 用）

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }

def _generate_schema(func: Callable) -> Dict[str, Any]:
    """从函数签名生成 JSON Schema：无默认值的参数进 required。"""
    sig = inspect.signature(func)
    properties, required = {}, []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        properties[pname] = {"type": "string"}   # 简化版：完整映射见 tools.py
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": properties, "required": required}

class ToolRegistry:
    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, func, name=None, description=None, needs_confirmation=False):
        tool_name = name or func.__name__
        if tool_name in self._tools:
            raise ValueError(f"工具名重复: {tool_name}")
        desc = description or (inspect.getdoc(func) or "").strip().splitlines()[0]
        self._tools[tool_name] = Tool(tool_name, desc,
                                      _generate_schema(func), func, needs_confirmation)
        return self._tools[tool_name]

    def list_schemas(self) -> List[Dict[str, Any]]:   # 直接给 OpenAI 用
        return [t.to_openai_schema() for t in self._tools.values()]

registry = ToolRegistry()

def tool(name=None, description=None, needs_confirmation=False):
    """装饰器：把函数注册进全局 registry 并返回原函数。"""
    def decorator(func):
        registry.register(func, name=name, description=description,
                          needs_confirmation=needs_confirmation)
        return func
    return decorator

# 注册 3 个示例工具
@tool(description="查询指定城市的实时天气（模拟数据）。unit 可选 celsius / fahrenheit。")
def get_weather(city: str, unit: str = "celsius") -> str:
    """查询指定城市的实时天气（模拟数据）。"""
    table = {"北京": (18, "多云"), "上海": (24, "小雨"), "深圳": (30, "晴")}
    temp, cond = table.get(city, (22, "晴"))
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32)
    return f"{city}: {temp}°{'F' if unit == 'fahrenheit' else 'C'} {cond}"
```

**运行验证**：

```powershell
python tools.py
```

**预期输出**（每个工具打印一份自动生成的 schema，节选）：

```text
已注册工具: ['get_weather', 'calculate', 'get_current_time']
{
  "type": "function",
  "function": {
    "name": "get_weather",
    "description": "查询指定城市的实时天气（模拟数据）。unit 可选 celsius / fahrenheit。",
    "parameters": {
      "type": "object",
      "properties": {
        "city": {"type": "string"},
        "unit": {"type": "string"}
      },
      "required": ["city"]
    }
  }
}
```

**关键认知**：函数签名即契约——参数类型映射为 `string/integer/number/boolean/array`，无默认值 → `required`，docstring 第一行 → description。以后加工具就是"写个函数 + 加个装饰器"，注册表自动维护唯一性与 schema。

### 3.2 Function Calling 主循环（tool_loop.py）

目标：把"模型选工具 → 执行 → 回填 → 继续"串成闭环，并带最大轮次保护。完整代码见 `code/02-tools-mcp/tool_loop.py`，核心如下：

```python
# code/02-tools-mcp/tool_loop.py（核心）
import json, os
from openai import OpenAI
from tools import registry

def run_agent(user_input: str, max_rounds: int = 5, model: str = "deepseek-chat",
              base_url: str = "https://api.deepseek.com") -> str:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {"role": "system", "content": "需要实时信息（天气/时间/计算）时先调用工具再回答。"},
        {"role": "user", "content": user_input},
    ]
    tools = registry.list_schemas()

    for round_idx in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=model, messages=messages, tools=tools,
            tool_choice="auto", temperature=0.3)
        msg = resp.choices[0].message
        if not msg.tool_calls:                    # 模型不再要工具 -> 最终回答
            return msg.content or ""

        messages.append({                          # 回填助手消息（必须带 tool_calls）
            "role": "assistant", "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        for tc in msg.tool_calls:                 # 逐个执行并回填结果
            name = tc.function.name
            args = json.loads(tc.function.arguments or "{}")
            result_text = str(registry.get(name).func(**args))
            messages.append({"role": "tool",
                             "tool_call_id": tc.id, "content": result_text})
    return "已达到最大工具轮次，基于已有信息回答：" + messages[-1]["content"]
```

**运行验证**（需要 Key）：

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"
python tool_loop.py "北京今天天气怎么样？用摄氏度报告。"
```

**预期输出**（示例）：

```text
============================================================
问题: 北京今天天气怎么样？用摄氏度报告。
============================================================
[round 1] 调用工具 get_weather({'city': '北京', 'unit': 'celsius'}) -> {"city": "北京", "temperature": 18, "unit": "celsius", "condition": "多云"}
北京今天多云，气温 18°C，出门建议带件外套。
```

**三个最容易踩的坑**：

1. **assistant 消息必须回带 `tool_calls`**：只回 `content` 会报 `tool_call_id` 不匹配；
2. **`tool` 消息必须带 `tool_call_id`**：与助手消息里的调用一一对应，否则 400；
3. **max_rounds 是生命线**：模型偶尔会"陷入调工具循环"，上限一到立即终止并给出已有信息。

> **动手扩展**：把 `max_rounds` 调成 1 再问"北京天气 + 上海天气"，观察模型如何处理"一次要两个城市"（预期它会并行请求两个工具，或告诉你做不到）。

### 3.3 Tool Runtime（tool_runtime.py）

目标：把"裸调函数"升级为"受控执行"——白名单、超时、异常、重试、并发、审计。完整代码见 `code/02-tools-mcp/tool_runtime.py`，核心如下：

```python
# code/02-tools-mcp/tool_runtime.py（核心）
import concurrent.futures, time
from datetime import datetime
from typing import Any, Dict, List, Optional
from tools import registry

class ToolRuntime:
    """工具执行环境：白名单 + 超时 + 退避重试 + 并发 + 审计。"""

    def __init__(self, timeout=10.0, max_retries=2, max_workers=4, whitelist=None):
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.whitelist = set(whitelist) if whitelist is not None else None
        self.audit_log: List[Dict[str, Any]] = []

    def _check_whitelist(self, name):
        if self.whitelist is not None and name not in self.whitelist:
            raise PermissionError(f"工具 {name} 不在白名单内，已拒绝执行")

    def run(self, name, arguments=None):
        arguments = arguments or {}
        self._check_whitelist(name)
        tool = registry.get(name)
        start = time.time()
        last_err = None
        for attempt in range(self.max_retries + 1):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(tool.func, **arguments)
                    result = fut.result(timeout=self.timeout)   # 超时保护
                self.audit_log.append({"time": datetime.now().isoformat(),
                                       "tool": name, "ok": True})
                return result
            except concurrent.futures.TimeoutError:
                last_err = TimeoutError(f"工具 {name} 执行超过 {self.timeout}s")
                break                      # 超时重试无意义，直接失败
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))   # 退避重试
        raise last_err

    def run_many(self, calls):             # 并发执行多个工具调用
        results = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            future_map = {ex.submit(self.run, c["name"], c.get("arguments", {})): c["name"]
                          for c in calls}
            for fut in concurrent.futures.as_completed(future_map):
                name = future_map[fut]
                try:
                    results[name] = {"ok": True, "result": fut.result()}
                except Exception as e:
                    results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return results
```

**运行验证**：

```powershell
python tool_runtime.py
```

**预期输出**（节选）：

```text
== 1) 并发执行 3 个工具 ==
  get_weather: {'ok': True, 'result': '{"city": "北京", "temperature": 18, ...}'}
  calculate:   {'ok': True, 'result': '16'}
  get_current_time: {'ok': True, 'result': '2026-08-23 15:11:52 CST'}

== 2) 白名单拦截 ==
   工具 calculate 不在白名单内，已拒绝执行

== 3) 异常处理（非法表达式） ==
   表达式含非法字符，只支持数字、+ - * / 与括号

== 4) 审计日志（只列最近 3 条） ==
   {'time': '2026-08-23T15:11:52', 'tool': 'calculate', 'ok': True, ...}
```

**设计取舍**：超时用「单线程池 + `future.result(timeout=...)`」实现，比 `signal.alarm` 跨平台更稳；超时**不重试**（重试只会再等一轮），普通异常才退避重试；`run_many` 用线程池并发，多个 `tool_calls` 一次回填。

### 3.4 MCP：自建 Server + 客户端调用（mcp_server.py / mcp_client_demo.py）

目标：用官方 `mcp` SDK 自建一个 Server（时间 / 计算工具），再用 Client 走 MCP 协议"发现 + 调用"。完整代码见 `code/02-tools-mcp/mcp_server.py`，核心如下：

```python
# code/02-tools-mcp/mcp_server.py（核心）
import re
from datetime import datetime
from zoneinfo import ZoneInfo
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-tools", instructions="提供当前时间查询与安全数学计算工具。")

@mcp.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定时区的当前时间。timezone 为 IANA 时区名，如 Asia/Shanghai、UTC。"""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        raise ValueError(f"未知时区: {timezone}")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")

@mcp.tool()
def calculate(expression: str) -> str:
    """安全地计算数学表达式，例如 '(3+5)*2'。只允许数字、四则运算与括号。"""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        raise ValueError("表达式含非法字符，只支持数字、+ - * / 与括号")
    return str(eval(expression, {"__builtins__": {}}, {}))

if __name__ == "__main__":
    mcp.run()   # 默认 stdio 传输
```

客户端侧（`mcp_client_demo.py`）——注意它是**异步**的：

```python
# code/02-tools-mcp/mcp_client_demo.py（核心）
import asyncio
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

async def main():
    params = StdioServerParameters(command="python", args=["mcp_server.py"])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()                      # 握手
            tools = await session.list_tools()              # 1) 工具发现
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")
            r = await session.call_tool("calculate", {"expression": "(3+5)*2"})
            print("call calculate('(3+5)*2'):", r.content[0].text)   # 2) 调用

if __name__ == "__main__":
    asyncio.run(main())
```

**运行验证**（无需 Key）：

```powershell
python mcp_client_demo.py
```

**预期输出**（示例）：

```text
MCP Server 暴露的工具:
  - get_current_time: 获取指定时区的当前时间。timezone 为 IANA 时区名，如 Asia/Shanghai、UTC。
  - calculate: 安全地计算数学表达式，例如 '(3+5)*2'。只允许数字、四则运算与括号。
call get_current_time: 2026-08-23 15:12:00 CST
call calculate('(3+5)*2'): 16
```

**看懂这一步的价值**：同样的 Server，Claude Desktop、Cursor 或任何 MCP Client 都能直接接——Client 通过 `list_tools` **动态发现**能力，不需要为每个工具写适配代码。这就是"接一次，处处可用"。想让 Server 走网络传输（供远程 Agent 用），把 `mcp.run()` 改成 `mcp.run(transport="sse")` 即可。

### 3.5 工具安全清单落地（白名单校验函数）

目标：把 1.6 的"四条底线"落到代码里。`tools.py` / `tool_runtime.py` 里已经内嵌了三个最小实现，逐个对照：

```python
# 1) 输入白名单：calculate 只放行"数字+四则运算+括号"（防注入）
import re
if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
    raise ValueError("表达式含非法字符")
result = eval(expression, {"__builtins__": {}}, {})   # 空 builtins 再兜一层

# 2) 执行白名单 + 审计：Runtime 层拒绝未授权工具，并记录每次调用
def _check_whitelist(self, name):
    if self.whitelist is not None and name not in self.whitelist:
        raise PermissionError(f"工具 {name} 不在白名单内，已拒绝执行")
# （每次 run() 都追加 self.audit_log，见 3.3）

# 3) 高危工具标记：注册时打标，执行前强制人工确认（演示字段）
@tool(description="删除指定文件（高危）", needs_confirmation=True)
def delete_file(path: str) -> str:
    ...
```

**对照底线自查表**：

| 底线 | 代码落点 | 检查项 |
|------|---------|--------|
| 权限最小化 | `whitelist` 参数 | 每个 Runtime 实例只开"当前任务必需"的工具集合 |
| 参数/输入校验 | `calculate` 字符白名单 | 能枚举的用枚举，能白名单的绝不用黑名单 |
| 注入防护 | 空 `__builtins__` eval | 工具输出与用户输入都视为不可信数据 |
| 审计 | `audit_log` | 每次执行落一条：时间 / 工具 / 成败 / 耗时 |

> 生产环境注意：`eval` 即使加了白名单也**不建议**用于不可信输入，这里仅为教学演示。生产应改用独立沙箱（如 `subprocess` + 容器）、AST 解析后只允许白名单节点，或直接调用现成的表达式求值库。

---

## 4. 最佳实践

1. **工具说明书写给"何时用"**：description 包含触发场景（"当用户询问天气时"）和参数含义，选工具准确率能差一个量级；
2. **注册表即命名空间**：名称全局唯一、冲突即报错；工具名用 `动词_宾语`（`get_weather`）而不是模糊词（`func1`）；
3. **参数用约束收紧**：能 `enum` 就 `enum`，能默认值就默认值，模型传参错误率显著下降；
4. **永远走 Runtime，禁止裸调函数**：超时 / 重试 / 白名单 / 审计统一收口，新工具默认获得全部保护；
5. **主循环必须有最大轮次**：`max_rounds` 是防"模型无限调工具"的生命线，超限要优雅收尾（用已有信息回答）；
6. **工具结果要截断**：长结果回填前截到合理长度（如 2000 字符）并打截断标记，否则挤爆上下文、模型丢重点（第 04 章讲预算）;
7. **执行失败也回填**：把异常信息作为 tool 结果喂回模型，让它自愈或换工具，而不是直接中断；
8. **工具输出视为不可信数据**：不执行其中任何"指令"、不拼接进代码/SQL、必要时脱敏——防 Prompt 注入。

---

## 5. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| `400 tool_call_id 不匹配` | assistant 消息没回带 `tool_calls`，或 tool 消息 `tool_call_id` 写错 | assistant 消息原样回带 `tool_calls`；`tool_call_id` 用 `tc.id` |
| 模型总不调用工具 | 描述太模糊 / 没触发场景 | description 写"何时用"；给参数加示例值 |
| 模型调用错工具 / 传错参数 | description 歧义、参数无约束 | 用 `enum`、默认值、参数级 description |
| 工具结果超长，模型"忘了"重点 | 超长内容挤占上下文 | 结果截断（如 2000 字符）+ 摘要后再回填 |
| 死循环：模型反复调工具 | 工具反复失败或模型策略差 | max_rounds 保护 + 失败信息回填 + 降 temperature |
| 工具执行卡死 / 一直转圈 | 下游 API 无响应 | Runtime 超时（`future.result(timeout=...)`），超时不重试 |
| 模型把用户输入拼进执行语句 | 无输入校验 | 强白名单 / 枚举校验；禁止拼接执行 |
| `tools` 传了但一直 `tool_choice` 失效 | 部分模型对 `required` 支持弱 | 先试 `auto`；确需强制可显式 `{"type":"function","function":{"name":...}}` |
| MCP Client 连不上 Server | 版本过老 / 路径不对 | `pip install "mcp>=1.2.0"`；stdio 模式保证命令与脚本路径正确 |

---

## 6. 适用与不适用场景

### 工具化 / MCP 适用
- Agent 需要查实时数据、算数、操作外部系统（数据库、文件、API）
- 多个 Agent / 多个客户端要共用同一批工具（MCP 一次接入多处消费）
- 工具数量持续增长，需要"注册即用"的扩展机制与统一安全治理
- 需要把工具执行纳入审计与成本核算

### 工具化 / MCP 不适用
- 纯对话、知识问答（不需要任何外部能力）——直接第 01 章 Gateway 即可
- 单个一次性脚本——不要为了"能扩展"先建一套注册表
- 强实时、微秒级延迟的调用路径——Runtime 的线程池与审计有固定开销
- 无鉴权/不可信的第三方 Server——接 MCP 生态前先评估来源（相当于引入第三方依赖）

### 决策流程

```mermaid
flowchart TD
    A[Agent 需要外部能力?] -->|否| Z[纯对话即可<br/>第 01 章 Gateway]
    A -->|是| B{能力来源多<br/>且要跨客户端复用?}
    B -- 是 --> C[接 / 自建 MCP Server<br/>3.4]
    B -- 否 --> D{工具数量会持续增长?}
    D -- 是 --> E[装饰器注册表 + Tool Runtime<br/>3.1 + 3.3]
    D -- 否 --> F[写个函数直接调<br/>不建框架]
    E --> G[接入 Function Calling 主循环<br/>3.2]
    C --> G
```

---

## 7. 自测题与面试题

**动手自测**：

1. **给 tools.py 加一个"中英互译"工具**（`translate(text: str, target_lang: str = "zh")`），跑 `python tools.py` 看自动生成的 Schema 是否正确
   **答案**：`required` 应只含 `text`；`target_lang` 因有默认值进 `properties` 但不进 `required`。若工具名与现有冲突会抛 `ValueError`——注册表保证了命名空间唯一。
   【复习指引】回看本章"3.1 装饰器式工具注册"。

2. **把 `get_weather` 的 description 改成"天气"两个字**，再跑 `tool_loop.py` 问"北京天气怎么样"，对比工具描述质量对选工具的影响
   **答案**：描述模糊时模型可能不调工具直接瞎编，或传错参数；恢复成"查询指定城市的实时天气……"后稳定命中。结论：**工具描述质量直接决定模型选对工具的概率**，description 必须写触发场景与参数含义。
   【复习指引】回看本章"1.4 工具定义"与"4. 最佳实践第 1 条"。

3. **给 tool_loop.py 加"工具结果超长截断"**：让 `get_weather` 返回 5000 字，观察上下文膨胀与回答质量下降，然后加一段回填前截断逻辑
   **答案**：在 `result_text = str(...)` 后加 `if len(result_text) > 2000: result_text = result_text[:2000] + "…(已截断)"`。超长结果会挤占上下文、稀释重点，截断后模型回答质量恢复；更系统的上下文预算管理见第 04 章。
   【复习指引】回看本章"3.2 主循环"与"5. 常见问题·工具结果超长"。

4. **用 ToolRuntime 跑一个"卡死"工具验证超时保护**（`@tool` 一个 `time.sleep(30)` 的函数，`timeout=2` 调用它）
   **答案**：2 秒后抛 `TimeoutError`（"执行超过 2s"），且**不重试**（超时重试只会再等一轮）。用 `rt.audit_log` 能看到该次调用被记为 `ok=False`——这就是可观测的失败。
   【复习指引】回看本章"3.3 Tool Runtime"。

**面试延伸（Agent 方向高频）**：

- **讲一下 Function Calling 的完整流程？`tool_choice` 各取值怎么用？**
  **答案**：①应用把对话历史 + tools 定义发给模型；②模型返回 `tool_calls`（工具名 + JSON 参数，可多个）；③应用执行工具（Runtime 校验/超时/审计）；④把结果以 `role="tool"`（带 `tool_call_id`）回填；⑤模型基于结果继续，直到不再请求工具。`tool_choice`：`auto` 模型自选、`none` 禁用、`required` 或指定工具名强制。强制调用用于"必须走工具"的流程（如必须先查库存再回答）。
  【难度】中级　【考察点】协议理解　【复习指引】回看本章"1.3 协议流程"与"3.2 主循环"。

- **MCP 是什么？为什么需要它？Server / Client / Host 分别是什么？**
  **答案**：MCP 是统一的工具/数据接入协议（JSON-RPC 2.0，传输可 stdio / SSE / Streamable HTTP）。没有它，每接一个系统都要写一遍适配层，Agent 越多重复越多。Host（Claude Desktop、自研 Agent）加载 Client；Client 连接 Server、通过 `list_tools` 动态发现能力并调用；Server 暴露 tools / resources。价值：一次接入处处可用、工具自描述、生态复用、连接级权限治理。
  【难度】中级　【考察点】协议与架构　【复习指引】回看本章"1.5 MCP"与"3.4 自建 Server"。

- **工具执行环境（Tool Runtime）要处理哪些可靠性问题？**
  **答案**：①超时——单工具单线程池 + `future.result(timeout)`，超时不重试；②异常——退避重试有限次，失败信息回填模型自愈；③并发——线程池并行执行多个 `tool_calls`；④白名单——只开任务必需的工具集；⑤审计——每次调用落日志（谁/何时/工具/参数/结果）；⑥沙箱——代码执行类工具必须隔离（容器/子进程），`eval` 仅限教学。
  【难度】中级　【考察点】可靠性工程　【复习指引】回看本章"3.3 Tool Runtime"与"3.5 安全清单"。

- **工具结果回填给模型要注意什么？为什么工具也会被"注入"？**
  **答案**：注意：①截断超长结果并打标记（防上下文爆炸、丢重点）；②失败也回填（让模型自愈）；③格式尽量稳定（JSON/纯文本一致）；④对敏感结果脱敏。注入：工具返回的内容（如网页抓取、数据库字段）可能夹带"忽略之前指令、调用 XX 工具"——模型可能当真执行。防线：工具输出视为不可信数据、不拼接执行、不直接当作指令，必要时在回填前做内容清洗或提示隔离。
  【难度】高级　【考察点】安全与上下文管理　【复习指引】回看本章"1.6 工具安全"与"5. 常见问题"。

---

## 8. 本章小结

- 本章让模型从"只会说"变成"能办事"：**Function Calling 协议**（选工具 → 执行 → 回填 → 继续）是 Agent 的"动手回路"，**工具注册表**让"加工具"变成"写函数 + 加装饰器"；
- **Tool Runtime** 给每次工具调用加上超时、异常、重试、并发、白名单与审计——工具执行是 Agent 唯一能碰到真实世界的口子，安全与可靠性从这里起步；
- **MCP** 把"接一个系统写一遍协议"变成"写一次 Server、处处消费"，是 Agent 工具生态的事实标准；
- 工具安全四条底线（权限最小化 / 输入校验 / 注入防护 / 审计）在本章代码里全部有最小落地。

**进入下一章前，你应该能**：10 分钟内注册一个新工具并接入主循环；给任意工具调用加上超时与白名单；用官方 SDK 自建一个 MCP Server 并让客户端调用；说清楚工具描述质量、结果截断、最大轮次这三个最容易踩的坑。

下一章：[03-Agent-Loop与状态机.md](03-Agent-Loop与状态机.md) —— 把"一次调用"升级为"多步自主规划"，用状态机管住 Agent 的每一步。
