# 第 01 章 · LLM API、Prompt 与结构化输出

> **本章目标**：解决"如何稳定调用模型"——从传统 HTTP API 迁移到 LLM API，掌握 Prompt、结构化输出与流式输出，并搭建统一的模型调用服务。
> **本章产出**：阶段一项目——LLM 统一模型调用服务（后续所有章节的"入口层"）。
> **前置要求**：本专题自包含，无需先学其他章节；建议具备 Python 基础与基本 HTTP/API 概念。
> **预计时长**：5~7 天
> **配套代码**：`code/01-llm-gateway/`

---

## 1. 概念解析

### 1.1 为什么 Agent 开发要先解决"稳定调用模型"

传统后端开发面对的是"确定性的 API"：入参固定、返回结构固定。而 LLM 调用有三个 Agent 场景必须解决的问题：

1. **不稳定**：模型可能返回格式错乱、超时、限流、答非所问；
2. **无记忆**：多轮对话的历史必须由应用自己维护；
3. **多头接入**：不同业务线各自接模型，API Key 散落、成本无法统计。

所以 Agent 工程的**第一层地基**是：把"调模型"这件事封装成一个统一、可靠、可观测的服务——这就是本章要做的 **LLM Gateway（模型网关）**。

```mermaid
flowchart LR
    subgraph 上层业务
        A[知识库问答]
        B[客服 Agent]
        C[数据分析]
    end
    subgraph 本章产出 LLM Gateway
        G[统一入口<br/>OpenAI Compatible]
        R[模型路由 / 降级]
        S[结构化输出]
        L[Token / Cost / Latency 日志]
    end
    subgraph 模型池
        M1[DeepSeek]
        M2[Qwen]
        M3[OpenAI]
    end
    A --> G
    B --> G
    C --> G
    G --> R
    R --> M1
    R --> M2
    R --> M3
    G --> S
    G --> L
```

**类比**：传统公司不会让每个业务线自己去拉水电，而是统一走"物业公司"。Gateway 就是这个物业公司——上层业务只面对一个接口，模型切换、限流降级、成本统计全在网关层完成。

### 1.2 LLM API 调用核心（本章必背）

> 本专题自包含，这里把主教程的 API 基础压缩成"够用清单"，逐项都会在本章实操中用上。

| 概念 | 说明 | 工程要点 |
|------|------|---------|
| **messages** | 对话消息列表：`system`（角色/规则）/ `user`（用户输入）/ `assistant`（模型回复，多轮需回传） | 模型无记忆，历史全由应用维护 |
| **Token** | 计费与上下文限制的最小单位（中文 1 字≈1~2 token，英文 1 词≈1~2 token） | 中文成本高于英文 |
| **Context Window** | 模型一次能处理的输入+输出最大 token 数 | 超长需截断/摘要/RAG |
| **temperature** | 随机性 0~2（0=确定，1+=创意） | 事实/JSON 用 0~0.3；文案用 0.7+ |
| **max_tokens** | 限制回复最大长度 | 防止超长烧钱 |
| **response_format** | 让模型按指定格式输出（如 `json_object` / `json_schema`） | 结构化输出的关键 |
| **stream** | 流式返回，逐块到达 | 打字机效果、首字延迟低 |

### 1.3 结构化输出：Agent 系统的"契约"

Agent 需要把模型的输出喂给程序逻辑（路由、工具参数、状态迁移）。**自然语言解析是不可靠的**——模型输出"我猜是正面"，程序无法稳定消费。解决方案：在调用层就约定好输出 Schema，让模型返回可解析、可校验的数据。

```mermaid
flowchart LR
    P[Prompt 要求 JSON] --> M[模型输出]
    M --> V{校验<br/>Pydantic / JSON Schema}
    V -- 通过 --> OK[反序列化为对象<br/>交给业务逻辑]
    V -- 失败 --> F[把错误反喂给模型<br/>带错误重试]
    F --> M
```

三条实现路线（由弱到强）：

| 路线 | 做法 | 可靠性 | 适用 |
|------|------|--------|------|
| Prompt 约定 | Prompt 里写明"只输出 JSON，字段为…" | 中（模型可能跑偏） | 快速原型 |
| JSON Mode | `response_format={"type":"json_object"}` | 较高（保证是 JSON） | 通用生产 |
| 原生结构化 | `json_schema` 透传（OpenAI/GPT-4o 等） | 高（模型保证合规） | 需要严格 Schema |

**注意**：JSON Mode 只保证"输出是 JSON"，不保证"字段符合预期"——所以**校验与纠错重试**是必须的（见 3.2）。

### 1.4 流式输出：用户体验的"首字延迟"

模型推理慢（首 token 可能要 1~5 秒），如果等完整结果再返回，用户会感觉"卡死"。流式输出（SSE）让第一个 token 一到就立刻开始渲染。

- **SSE（Server-Sent Events）**：基于 HTTP 长连接，服务端逐块推送 `data: xxx\n\n`，客户端逐块消费；
- **服务端**：FastAPI `StreamingResponse(gen(), media_type="text/event-stream")`；
- **客户端**：浏览器 `EventSource` / `fetch` + `ReadableStream`；命令行 `requests` 流式迭代。

### 1.5 LLM Gateway：Agent 工程的第一层地基

Gateway 不是一个"可选的花架子"，而是后续所有章节的公共入口：

| 能力 | 解决什么问题 | 对应章节复用 |
|------|-------------|-------------|
| 统一接入 | 业务线只面对一个 OpenAI 兼容接口 | 02~07 章全部 |
| 模型路由/降级 | 主模型挂了自动切换，省钱（简单任务用小模型） | 05 章路由 |
| 结构化输出 | 上层组件拿到可解析数据 | 02 工具、03 状态机 |
| 流式代理 | 逐块转发，保持低延迟 | 02~07 章交互 |
| 成本留痕 | 每次调用记录 Token/延迟，可统计可告警 | 06 章观测 |

---

## 2. 准备工作

### 2.1 获取 API Key（至少一家）

1. **DeepSeek**（推荐，OpenAI 兼容、便宜）：platform.deepseek.com 注册 → 创建 Key → 充值少量余额；
2. 可选备用：**Qwen（阿里百炼 dashscope）** 或 OpenAI —— 用于体验多厂商与降级效果；
3. **安全铁律**：Key 放环境变量，绝不硬编码、绝不提交 git。

```powershell
# Windows PowerShell：临时设置
$env:DEEPSEEK_API_KEY = "sk-你的key"
$env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 可选
```

### 2.2 安装依赖

```powershell
pip install openai fastapi uvicorn pydantic requests
```

> 目录约定：本章全部代码在 `code/01-llm-gateway/`，先看 `README.md`。

---

## 3. 实操案例

### 3.1 多厂商统一调用封装（llm_client.py）

目标：一套代码切换多家厂商，自动重试，返回干净文本。完整代码见 `code/01-llm-gateway/llm_client.py`，核心如下：

```python
# code/01-llm-gateway/llm_client.py（核心）
import os, time
from openai import OpenAI

PROVIDERS = {
    "deepseek": {"base_url": "https://api.deepseek.com",  "env": "DEEPSEEK_API_KEY",  "model": "deepseek-chat"},
    "qwen":     {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "env": "DASHSCOPE_API_KEY", "model": "qwen-plus"},
    "openai":   {"base_url": "https://api.openai.com/v1", "env": "OPENAI_API_KEY",   "model": "gpt-4o-mini"},
}

class LLMClient:
    """统一模型调用：多厂商 + 超时 + 重试"""

    def __init__(self, provider="deepseek", model=None, timeout=60, max_retries=2):
        cfg = PROVIDERS[provider]
        api_key = os.environ.get(cfg["env"])
        if not api_key:
            raise RuntimeError(f"缺少环境变量 {cfg['env']}")
        self.client = OpenAI(api_key=api_key, base_url=cfg["base_url"], timeout=timeout)
        self.model = model or cfg["model"]
        self.max_retries = max_retries

    def chat(self, messages, temperature=0.3, max_tokens=1024,
             response_format=None, stream=False):
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model, messages=messages,
                    temperature=temperature, max_tokens=max_tokens,
                    response_format=response_format, stream=stream,
                )
                if stream:
                    return "".join(c.choices[0].delta.content or ""
                                   for c in resp if c.choices and c.choices[0].delta)
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                print(f"[重试 {attempt+1}] {e}")
                time.sleep(1.5 * (attempt + 1))   # 退避重试
```

**运行验证**：

```python
from llm_client import LLMClient

llm = LLMClient("deepseek")          # 切换 qwen/openai 只改这里
answer = llm.chat([{"role": "user", "content": "用一句话介绍什么是 Agent"}],
                  temperature=0.3)
print(answer)
```

**预期输出**（示例）：

```text
Agent 是能自主规划、调用工具、多步执行，最终独立完成复杂任务的智能体程序。
```

**动手扩展**：把 `provider` 换成 `"qwen"`，同一段代码直接运行——这就是"OpenAI 兼容格式，一套代码多家模型"。

### 3.2 结构化输出 + 校验纠错（structured_output.py）

目标：让模型返回可解析、可校验的数据，失败自动带错误重试。完整代码见 `code/01-llm-gateway/structured_output.py`，核心如下：

```python
# code/01-llm-gateway/structured_output.py（核心）
import json
from typing import List, Literal
from pydantic import BaseModel, ValidationError

class SentimentResult(BaseModel):
    sentiment: Literal["positive", "negative", "neutral"]
    score: int                 # 1~5
    keywords: List[str]
    summary: str

def extract_with_retry(llm, text, max_retries=3) -> SentimentResult:
    schema_hint = '{"sentiment": "positive|negative|neutral", "score": 1-5, '
    schema_hint += '"keywords": ["..."], "summary": "一句话"}'
    prompt = f"""从以下评论提取信息，只输出 JSON，不要任何解释。
要求的 JSON 结构：{schema_hint}

评论：{text}"""

    for attempt in range(max_retries):
        content = llm.chat([{"role": "user", "content": prompt}],
                           temperature=0,
                           response_format={"type": "json_object"})
        try:
            data = json.loads(content)                  # 1. 先保证是合法 JSON
            return SentimentResult(**data)              # 2. Pydantic 校验字段
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"重试 {max_retries} 次仍无法解析: {e}") from e
            print(f"[校验失败 {attempt+1}] 反喂错误给模型重试: {e}")
            # 3. 纠错：把错误信息反喂给模型，让它自修正
            prompt += f"\n\n上次输出解析失败，错误：{e}\n请重新输出符合要求的 JSON。"
    raise RuntimeError("unreachable")
```

**运行验证**：

```python
from llm_client import LLMClient
from structured_output import extract_with_retry

llm = LLMClient("deepseek")
r = extract_with_retry(llm, "这家店的牛肉面真好吃，就是上菜有点慢。")
print(r)                       # sentiment='positive' score=4 ...
print(r.keywords)              # ['好吃', '上菜慢']
```

**预期输出**（示例）：

```text
sentiment='positive' score=4 keywords=['好吃', '上菜慢'] summary='味道好但上菜慢'
```

**关键认知**：`json.loads` 保证"是 JSON"，Pydantic 保证"字段对"。模型偶尔会漏字段、类型错误——**把校验错误反喂回去重试**，成功率能从 ~80% 提到 99%+。

### 3.3 流式输出（streaming_demo.py）

目标：FastAPI 提供 SSE 流式接口 + 客户端逐块消费。完整代码见 `code/01-llm-gateway/streaming_demo.py`：

```python
# code/01-llm-gateway/streaming_demo.py（核心：服务端）
import os
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI

app = FastAPI()
client = OpenAI(api_key=os.environ.get("DEEPSEEK_API_KEY"),
                base_url="https://api.deepseek.com")

@app.post("/chat/stream")
def chat_stream(body: dict):
    messages = body["messages"]
    def gen():
        stream = client.chat.completions.create(
            model="deepseek-chat", messages=messages, stream=True)
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"     # SSE 格式
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")
```

**客户端逐块消费**（同文件 `consume()`）：

```python
import requests

def consume():
    resp = requests.post(
        "http://localhost:8000/chat/stream",
        json={"messages": [{"role": "user", "content": "讲个程序员冷笑话"}]},
        stream=True,
    )
    for line in resp.iter_lines():
        if line.startswith(b"data: ") and line != b"data: [DONE]":
            print(line[6:].decode("utf-8", errors="ignore"), end="", flush=True)
    print()
```

**运行**：

```powershell
uvicorn streaming_demo:app --port 8000
# 另开终端
python -c "from streaming_demo import consume; consume()"
```

**预期效果**：文字一个词一个词蹦出来（打字机效果）。这就是生产环境 Chat 类应用的标配交互。

> **为什么要流式**：同样 500 token 的回答，非流式要等 5~10 秒才有"任何反馈"；流式 0.5 秒开始出字，体感完全不同。

### 3.4 Prompt 模板库（prompt_templates.py）

目标：把可复用的 System Prompt 做成模板，参数化渲染，便于版本管理。完整代码见 `code/01-llm-gateway/prompt_templates.py`：

```python
# code/01-llm-gateway/prompt_templates.py（核心）
class PromptTemplates:
    """集中管理 System Prompt：可复用、可版本化"""

    TRANSLATOR = (
        "你是一位专业{lang}翻译。只输出译文，不解释、不添加任何说明。"
    )
    EXTRACTOR = (
        "你是信息抽取助手。从用户输入中提取 {fields}，只输出 JSON，不要任何解释。"
    )
    AGENT_BASE = (
        "你是 {role}。你只能基于给定资料与工具结果回答，"
        "不确定时明确说不知道，禁止编造。"
    )

    @classmethod
    def render(cls, name: str, **kwargs) -> str:
        template = getattr(cls, name.upper())
        return template.format(**kwargs)
```

**使用**：

```python
from prompt_templates import PromptTemplates

sys = PromptTemplates.render("translator", lang="中英互译")
llm.chat([{"role": "system", "content": sys},
          {"role": "user", "content": "Hello world"}])
```

**要点**：模板变量用 `{lang}` 这类占位，内容集中管理；升级 Prompt 相当于升级"岗位说明书"，应走版本管理与灰度（第 06 章展开）。

### 3.5 阶段一项目：LLM 统一模型调用服务（gateway.py）

把 3.1~3.4 整合成**可上线的 Gateway 服务**，完整代码见 `code/01-llm-gateway/gateway.py`，核心设计：

| 模块 | 功能 |
|------|------|
| `POST /v1/chat/completions` | OpenAI 兼容接口（非流式 + 流式） |
| 模型路由 | 请求指定 `provider` / `model`，缺省用 DeepSeek |
| 主备降级 | 主模型异常自动切换到备用厂商（fallback） |
| 结构化输出 | `response_format` 透传，上层可传 `json_object` |
| 成本留痕 | 每次调用打印 JSON 日志：provider/model/延迟/Token 数 |
| Pydantic 校验 | 请求入参、响应出参各拦截一次 |

```python
# code/01-llm-gateway/gateway.py（核心：路由 + 降级 + 日志）
import json, os, time
from typing import Any, Dict, List, Optional
from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

PROVIDERS = {  # 与 llm_client 一致
    "deepseek": {"base_url": "https://api.deepseek.com",  "env": "DEEPSEEK_API_KEY",  "model": "deepseek-chat"},
    "qwen":     {"base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1", "env": "DASHSCOPE_API_KEY", "model": "qwen-plus"},
}
DEFAULT_PROVIDER = "deepseek"
FALLBACK_PROVIDER = "qwen"          # 主模型失败时降级

class ChatMessage(BaseModel):
    role: str
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    provider: Optional[str] = None
    model: Optional[str] = None
    temperature: float = 0.3
    max_tokens: int = 1024
    stream: bool = False
    system_prompt: Optional[str] = None                 # 可选临时覆盖
    response_format: Optional[Dict[str, Any]] = None    # 结构化输出透传

app = FastAPI(title="LLM Gateway", version="0.1.0")
_clients: Dict[str, OpenAI] = {}

def get_client(provider: str) -> OpenAI:
    if provider not in _clients:
        cfg = PROVIDERS[provider]
        key = os.environ.get(cfg["env"])
        if not key:
            raise HTTPException(500, f"缺少环境变量 {cfg['env']}")
        _clients[provider] = OpenAI(api_key=key, base_url=cfg["base_url"])
    return _clients[provider]

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest):
    provider = req.provider or DEFAULT_PROVIDER
    cfg = PROVIDERS[provider]
    msgs = [m.model_dump() for m in req.messages]
    if req.system_prompt:                       # 临时覆盖 System Prompt
        msgs.insert(0, {"role": "system", "content": req.system_prompt})
    kwargs = dict(model=req.model or cfg["model"], messages=msgs,
                  temperature=req.temperature, max_tokens=req.max_tokens,
                  stream=req.stream)
    if req.response_format:
        kwargs["response_format"] = req.response_format

    start = time.time()
    try:
        resp = get_client(provider).chat.completions.create(**kwargs)
    except Exception as e:
        if FALLBACK_PROVIDER and FALLBACK_PROVIDER != provider:
            print(f"[gateway] {provider} 调用失败，降级到 {FALLBACK_PROVIDER}: {e}")
            provider, cfg = FALLBACK_PROVIDER, PROVIDERS[FALLBACK_PROVIDER]
            kwargs["model"] = req.model or cfg["model"]
            resp = get_client(provider).chat.completions.create(**kwargs)
        else:
            raise HTTPException(502, f"模型调用失败: {e}")
    latency = round(time.time() - start, 2)

    if req.stream:                              # 流式代理（SSE 透传）
        def gen():
            for chunk in resp:
                yield f"data: {chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"
        return StreamingResponse(gen(), media_type="text/event-stream")

    usage = resp.usage                          # 成本留痕
    print(json.dumps({
        "event": "chat", "provider": provider, "model": req.model or cfg["model"],
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
    }, ensure_ascii=False))
    return resp.model_dump()
```

**运行与验证**：

```powershell
# 终端 1：启动服务
$env:DEEPSEEK_API_KEY = "sk-你的key"
uvicorn gateway:app --port 8000
```

```powershell
# 终端 2：非流式调用
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"你好\"}]}"

# 流式调用
curl -N -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"讲个笑话\"}],\"stream\":true}"

# 结构化输出 + 降级示例
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"这家店很棒\"}],\"response_format\":{\"type\":\"json_object\"},\"provider\":\"deepseek\"}"
```

**预期服务端日志**（非流式每次调用打一行）：

```text
INFO: 127.0.0.1:60000 - "POST /v1/chat/completions HTTP/1.1" 200 OK
{"event": "chat", "provider": "deepseek", "model": "deepseek-chat", "latency_s": 0.85, "prompt_tokens": 10, "completion_tokens": 21, "total_tokens": 31}
```

> **阶段一达成**：业务线只需要面对 `POST /v1/chat/completions` 一个接口；模型切换改一个参数；主模型挂了自动降级；每次调用留下成本痕迹。这正是后面所有章节（工具、状态机、记忆、多智能体）都要挂上去的"入口层"。

---

## 4. 最佳实践

1. **Key 只进环境变量**：代码里出现的 Key 一律视为泄露事故，用后即删；
2. **统一封装，禁止到处直连 SDK**：所有调用走 Gateway/LLMClient，才能统一重试、日志、降级；
3. **结构化输出必配校验+重试**：JSON Mode ≠ 字段正确，把校验错误反喂模型；
4. **流式优先**：任何面向用户的生成场景都用流式，首字延迟决定体验；
5. **显式设置参数**：`temperature`/`max_tokens` 每个调用显式传，避免"继承默认值"的隐性行为；
6. **多轮历史做窗口管理**：超上下文时截断+摘要（第 04 章系统讲）；
7. **成本留痕**：每次调用记录 token，没数据就无法优化成本；
8. **降级不是兜底幻觉**：降级到备用模型前先确认备用模型行为差异（如不支持某些工具）。

---

## 5. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| `401 Unauthorized` | Key 错误/未设置 | 检查环境变量；`base_url` 是否拼错 |
| `404 model not found` | 模型名写错 | 按厂商文档核对（DeepSeek 用 `deepseek-chat`） |
| 流式报错 / 不逐块输出 | 用了异步生成器阻塞事件循环 | 用**同步**生成器交给 `StreamingResponse`（线程池执行） |
| 返回的不是 JSON / JSON 解析失败 | 模型跑偏或带了 Markdown 包裹 | 用 `response_format=json_object`；清理 ` ```json ` 包裹；校验失败重试 |
| 字段总是缺 / 类型错 | 只保证"是 JSON"没保证"字段对" | 加 Pydantic 校验 + 错误反喂重试 |
| 输出被截断 | 超过 max_tokens | 调大；或分段生成 |
| 上下文超长 | 历史越攒越多 | 滚动窗口 + 摘要（第 04 章） |
| 主模型经常失败 | 网络/配额/限流 | 网关层退避重试 + 降级备用 |
| Key 被盗刷 | Key 泄露到 git/日志 | 立即删除重建；扫仓库历史 |
| 中文 cost 高 | 中文 token 密度低 | 压缩历史、用缓存、路由小模型 |

---

## 6. 适用与不适用场景

### 统一 Gateway 适用
- 多业务线都要接模型（统一接入、统一成本）
- 需要模型切换 / 降级 / 灰度
- 需要成本统计与限流治理
- Agent 类系统（后续工具、状态机都挂在网关之上）

### 统一 Gateway 不适用
- 单点小工具、一次性的脚本（直接调 SDK 即可，别过度设计）
- 强实时、对网关附加延迟敏感（<10ms 量级，网关本身有开销）
- 无"多模型/多业务"诉求的极简项目

### 决策流程

```mermaid
flowchart TD
    A[要接入大模型] --> B{多个业务线 / 多模型 / 要降级成本统计?}
    B -- 是 --> C[搭 LLM Gateway<br/>本章 3.5]
    B -- 否 --> D{输出要程序消费?}
    D -- 是 --> E[直接 SDK + 结构化输出<br/>3.1~3.3]
    D -- 否 --> F[直接 SDK 调 chat<br/>最简单]
```

---

## 7. 自测题与面试题

**动手自测**：

1. **用 llm_client.py 同时跑 DeepSeek 和 Qwen，对比输出质量与速度**
   **答案**：切换 `provider` 参数即可；对比点：中文质量、首字延迟、成本。结论记录下来，这就是"模型路由"的第一手依据（第 05 章做路由时用）。
   【复习指引】回看本章"3.1 多厂商统一调用封装"。

2. **给 3.2 的结构化输出加一个"未知字段容错"**（模型多输出一个字段时不要报错）
   **答案**：Pydantic 默认忽略多余字段；若要禁止则设 `model_config = ConfigDict(extra="forbid")`。容错场景建议默认忽略，更稳。
   【复习指引】回看本章"3.2 结构化输出 + 校验纠错"。

3. **把 3.3 流式接口改成支持"中断"**（客户端断开时服务端停止生成）
   **答案**：FastAPI 依赖 `request.is_disconnected()` 轮询，或传 `CancelledError`；简化做法：生成器内每轮检查断开标志再决定是否继续 yield，避免 Token 浪费。
   【复习指引】回看本章"1.4 流式输出"。

4. **给 gateway.py 增加"按业务线记成本"**（请求里加 `biz` 字段，日志里带上）
   **答案**：在 `ChatRequest` 加 `biz: Optional[str]`；日志 dict 里加 `"biz": req.biz`。这就是成本中心的最小实现（第 06 章做成大盘）。
   【复习指引】回看本章"3.5 阶段一项目"。

**面试延伸（Agent 方向高频）**：

- **为什么 Agent 系统需要结构化输出？只用自然语言回复不行吗？**
  **答案**：Agent 的输出要喂给程序逻辑（路由、工具参数、状态迁移），自然语言无法稳定解析。结构化输出 = 约定 Schema + 校验 + 纠错重试，让"模型 → 程序"成为可靠管道。可靠性链路：Prompt 约定 < JSON Mode < 原生 json_schema，且任何方式都要配套校验。
  【难度】中级　【考察点】Agent 数据管道　【复习指引】回看本章"1.3 结构化输出"。

- **流式输出是什么？怎么实现？相比非流式有哪些工程差异？**
  **答案**：SSE 基于 HTTP 长连接逐块推送，实现打字机效果、降低首字延迟。服务端 FastAPI `StreamingResponse` + 同步生成器；客户端逐块消费。差异：①流式后无法拿到完整 usage 统计，需要另算或聚合；②异常处理从"请求级"变成"流中断处理"；③网关要透传 SSE 而不是缓存整个响应。
  【难度】中级　【考察点】流式架构　【复习指引】回看本章"3.3 流式输出"。

- **如何做模型调用的重试与降级？重试和降级有什么区别？**
  **答案**：重试 = 同一模型再试（应对瞬时网络/限流），用退避策略，且只对"幂等请求"重试；降级 = 切到备用模型（应对模型持续不可用），需预判备用模型的行为差异。工程上：客户端退避重试 1~2 次 → 网关 fallback 到备用厂商 → 仍失败返回友好错误。
  【难度】中级　【考察点】可靠性工程　【复习指引】回看本章"3.1 重试"与"3.5 降级"。

- **Token 成本怎么控制？**（Agent 场景）
  **答案**：①精简上下文（摘要、只传相关片段，第 04 章）；②模型路由——简单任务用便宜小模型；③语义缓存——相同/相似请求复用结果；④流式 + max_tokens 限长；⑤Gateway 层记录每请求 token，设预算与告警。
  【难度】中级　【考察点】成本治理　【复习指引】回看本章"4. 最佳实践"与"3.5 成本留痕"。

---

## 8. 本章小结

- 本章解决了 Agent 工程的**第一层地基**：稳定、统一、可观测地调用模型；
- 三大核心能力：**多厂商统一封装**（一套代码切换）、**结构化输出**（契约 + 校验 + 纠错）、**流式输出**（体感与延迟）；
- Prompt 模板集中管理，让"岗位说明书"可复用、可版本化；
- 阶段一产出 **LLM Gateway**：OpenAI 兼容接口 + 路由/降级 + 成本留痕，后续所有章节（工具、状态机、记忆、多智能体、观测）都挂在这层之上。

**进入下一章前，你应该能**：10 分钟内从零起一个 Gateway 服务；模型输出格式错了能自愈；主模型挂了应用不中断。

下一章：[02-Function-Calling与MCP.md](02-Function-Calling与MCP.md) —— 让模型能"动手做事"。
