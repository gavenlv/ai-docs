# 专题/AI-Agent开发专题/code/06-observability/gateway_observable.py
"""可观测 Gateway：第 01 章 gateway.py 的工程化增强版。

在第 01 章基础上新增：
- Trace：一次请求 = 一条链路（模型调用 Span），GET /traces/latest 可查最近链路
- 指标：请求数 / 耗时直方图 / Token 计数，GET /metrics 导出 Prometheus 文本
- 限流：内存滑动窗口，超限返回 429 + Retry-After
- 审计：审计日志（谁 / 何时 / 调了什么 / 结果如何，内容自动脱敏）
- 配置：全部来自环境变量（config.py），API Key 不落库

复用第 01 章 code/01-llm-gateway/llm_client.py：
    PROVIDERS（厂商配置）+ LLMClient（OpenAI 兼容客户端封装）

运行：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    $env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 备用，可选
    uvicorn gateway_observable:app --port 8000
"""
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

# 保证无论从哪个目录启动都能 import 本目录与第 01 章模块
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))

# 复用第 01 章代码：厂商配置 + OpenAI 兼容客户端（本目录不重复实现）
from llm_client import LLMClient, PROVIDERS  # noqa: E402

from fastapi import FastAPI, HTTPException, Request, Response  # noqa: E402
from fastapi.responses import StreamingResponse  # noqa: E402
from pydantic import BaseModel  # noqa: E402

from config import load_config  # noqa: E402
from logger import get_logger  # noqa: E402
from metrics import Metrics  # noqa: E402
from trace import Tracer  # noqa: E402

cfg = load_config()
log = get_logger("gateway", level=cfg.log_level)
metrics = Metrics()

# ---- 指标注册（Prometheus 语义命名）----
REQ_COUNT = metrics.counter("agent_http_requests_total", "Agent 网关 HTTP 请求总数")
ERR_COUNT = metrics.counter("agent_http_errors_total", "Agent 网关内部错误总数")
LLM_CALLS = metrics.counter("agent_llm_calls_total", "模型调用次数")
TOKENS = metrics.counter("agent_llm_tokens_total", "模型调用 Token 总数")
DURATION = metrics.histogram("agent_http_duration_seconds", "Agent 网关 HTTP 请求耗时（秒）")
LLM_DURATION = metrics.histogram("agent_llm_duration_seconds", "模型调用耗时（秒）")

app = FastAPI(title="Observable Agent Gateway", version="0.1.0")

_clients: Dict[str, LLMClient] = {}


def get_llm(provider: str) -> LLMClient:
    """获取（懒加载）指定厂商的客户端；缺 Key / 未知厂商直接报错。"""
    if provider not in _clients:
        if provider not in PROVIDERS:
            raise HTTPException(400, f"未知 provider: {provider}")
        env = PROVIDERS[provider]["env"]
        if not os.environ.get(env):
            raise HTTPException(500, f"缺少环境变量 {env}")
        _clients[provider] = LLMClient(provider)
    return _clients[provider]


# ---- 限流：内存滑动窗口（单实例演示；多实例请改用 Redis 等共享计数）----
_rate_window: Dict[str, List[float]] = {}


def check_rate_limit(key: str, limit_per_min: Optional[int] = None) -> bool:
    limit = limit_per_min if limit_per_min is not None else cfg.rate_limit_per_min
    now = time.time()
    hits = _rate_window.setdefault(key, [])
    while hits and hits[0] < now - 60:        # 只保留最近 60 秒
        hits.pop(0)
    if len(hits) >= limit:
        return False
    hits.append(now)
    return True


# ---- 请求模型 ----
class ChatMessage(BaseModel):
    role: str
    content: str


class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    provider: Optional[str] = None
    model: Optional[str] = None
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    stream: bool = False
    system_prompt: Optional[str] = None
    response_format: Optional[Dict[str, Any]] = None
    biz: str = "default"                     # 成本中心：业务线标识
    user_id: Optional[str] = None            # 审计：调用方标识


# ---- 审计：调用留痕（内容由 logger 自动脱敏）----
def write_audit(request: Request, req: ChatRequest, provider: str, model: str,
                status: str, latency_s: float) -> None:
    if not cfg.audit_enabled:
        return
    log.info("audit",
             client_ip=request.client.host if request.client else None,
             method=request.method,
             path=request.url.path,
             user_id=req.user_id,
             biz=req.biz,
             provider=provider,
             model=model,
             status=status,
             latency_s=latency_s,
             stream=req.stream,
             user_content=req.messages[-1].content[:200] if req.messages else None)


# 最近 N 条 trace（演示用；生产上报到 Trace 后端如 Jaeger / Langfuse）
_recent_traces: List[str] = []


def _do_chat(req: ChatRequest, provider: str, model: str, tracer: Tracer) -> Any:
    """真正的模型调用：挂 Trace Span + 指标 + 降级。"""
    llm = get_llm(provider)
    msgs = [m.model_dump() for m in req.messages]
    if req.system_prompt:
        msgs.insert(0, {"role": "system", "content": req.system_prompt})
    kwargs = dict(
        model=model,
        messages=msgs,
        temperature=req.temperature if req.temperature is not None else cfg.temperature,
        max_tokens=req.max_tokens or cfg.max_tokens,
        stream=req.stream,
    )
    if req.response_format:
        kwargs["response_format"] = req.response_format

    start = time.time()
    with tracer.span("llm.chat", kind="llm", provider=provider, model=model,
                     stream=req.stream) as llm_span:
        try:
            resp = llm.client.chat.completions.create(**kwargs)
        except Exception as e:
            if cfg.fallback_provider and cfg.fallback_provider != provider:
                log.warn("fallback", from_provider=provider,
                         to=cfg.fallback_provider, error=str(e))
                provider = cfg.fallback_provider
                llm = get_llm(provider)
                kwargs["model"] = req.model or PROVIDERS[provider]["model"]
                llm_span.attributes["fallback_to"] = cfg.fallback_provider
                resp = llm.client.chat.completions.create(**kwargs)
            else:
                raise
        llm_latency = round(time.time() - start, 3)
        LLM_DURATION.observe(llm_latency, provider=provider)

        if req.stream:                        # 流式：SSE 透传（同步生成器）
            def gen():
                for chunk in resp:
                    yield f"data: {chunk.model_dump_json()}\n\n"
                yield "data: [DONE]\n\n"
            LLM_CALLS.inc(provider=provider, stream="true")
            return StreamingResponse(gen(), media_type="text/event-stream")

        usage = resp.usage                    # 非流式可拿到完整 usage
        prompt_tokens = usage.prompt_tokens if usage else None
        completion_tokens = usage.completion_tokens if usage else None
        llm_span.attributes["prompt_tokens"] = prompt_tokens
        llm_span.attributes["completion_tokens"] = completion_tokens
        if usage:
            TOKENS.inc(usage.total_tokens, provider=provider)
        LLM_CALLS.inc(provider=provider, stream="false")
        return resp.model_dump()


@app.post("/v1/chat/completions")
def chat_completions(req: ChatRequest, request: Request):
    # 1. 限流（按用户或 IP）
    limit_key = req.user_id or (request.client.host if request.client else "unknown")
    if not check_rate_limit(limit_key):
        REQ_COUNT.inc(endpoint="/v1/chat/completions", code="429")
        return Response(content='{"error":"rate_limited"}', status_code=429,
                        media_type="application/json",
                        headers={"Retry-After": "60"})

    # 2. 建 Trace 根
    tracer = Tracer("chat", biz=req.biz, user_id=req.user_id)
    start = time.time()
    provider = req.provider or cfg.provider
    model = req.model or PROVIDERS[provider]["model"]
    status = "ok"
    try:
        result = _do_chat(req, provider, model, tracer)
    except HTTPException:
        status = "error"
        raise
    except Exception as e:
        status = "error"
        ERR_COUNT.inc(endpoint="/v1/chat/completions", provider=provider)
        log.error("chat_failed", provider=provider, model=model, error=str(e))
        raise HTTPException(502, f"模型调用失败: {e}")
    finally:
        latency = round(time.time() - start, 3)
        REQ_COUNT.inc(endpoint="/v1/chat/completions",
                      provider=provider, code="200" if status == "ok" else "500")
        DURATION.observe(latency, endpoint="/v1/chat/completions")
        write_audit(request, req, provider, model, status, latency)
        log.info("request_done", trace_id=tracer.root.trace_id, provider=provider,
                 model=model, status=status, latency_s=latency)
        _recent_traces.append(tracer.export_json())
        if len(_recent_traces) > 50:
            _recent_traces.pop(0)
    return result


@app.get("/health")
def health():
    return {"status": "ok", "service": "agent-gateway", "version": "0.1.0"}


@app.get("/metrics")
def metrics_endpoint():
    """Prometheus 文本格式指标（供 Prometheus 抓取 / 手动 curl 查看）。"""
    return Response(content=metrics.to_prometheus(), media_type="text/plain")


@app.get("/traces/latest")
def latest_trace():
    """演示：最近一次请求的完整 Trace 链路。"""
    if not _recent_traces:
        return {"trace_id": None, "root": None}
    return json.loads(_recent_traces[-1])


if __name__ == "__main__":
    print("=== 可观测 Gateway 配置（不含密钥）===")
    print(json.dumps(cfg.model_dump(), ensure_ascii=False, indent=2))
    print("\n=== 当前指标快照（Prometheus 文本格式）===")
    print(metrics.to_prometheus() or "(尚无指标：启动服务并调用 /v1/chat/completions 后再看)")
