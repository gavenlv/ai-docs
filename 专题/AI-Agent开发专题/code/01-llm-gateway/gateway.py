# 专题/AI-Agent开发专题/code/01-llm-gateway/gateway.py
"""阶段一项目：LLM 统一模型调用服务（Gateway）。

- OpenAI Compatible 接口：POST /v1/chat/completions（非流式 + 流式）
- 多模型路由：请求可指定 provider / model，缺省用 DeepSeek
- 主备降级：主模型调用失败自动切换到备用厂商（fallback）
- 结构化输出：response_format 透传（如 json_object）
- 成本留痕：每次调用打印 JSON 日志（provider/model/延迟/Token）
- Pydantic 校验：请求入参、响应出参各拦截一次

运行：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    $env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 备用，可选
    uvicorn gateway:app --port 8000
"""
import json
import os
import time
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from openai import OpenAI
from pydantic import BaseModel

PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env": "DASHSCOPE_API_KEY",
        "model": "qwen-plus",
    },
}
DEFAULT_PROVIDER = "deepseek"
FALLBACK_PROVIDER = "qwen"  # 主模型失败时降级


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
    system_prompt: Optional[str] = None  # 可选：临时覆盖 System Prompt
    response_format: Optional[Dict[str, Any]] = None  # 结构化输出透传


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
    if req.system_prompt:  # 临时覆盖 System Prompt
        msgs.insert(0, {"role": "system", "content": req.system_prompt})
    kwargs = dict(
        model=req.model or cfg["model"],
        messages=msgs,
        temperature=req.temperature,
        max_tokens=req.max_tokens,
        stream=req.stream,
    )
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

    if req.stream:  # 流式代理（SSE 透传）
        def gen():
            for chunk in resp:
                yield f"data: {chunk.model_dump_json()}\n\n"
            yield "data: [DONE]\n\n"

        return StreamingResponse(gen(), media_type="text/event-stream")

    # 非流式：成本留痕
    usage = resp.usage
    print(json.dumps({
        "event": "chat",
        "provider": provider,
        "model": req.model or cfg["model"],
        "latency_s": latency,
        "prompt_tokens": usage.prompt_tokens if usage else None,
        "completion_tokens": usage.completion_tokens if usage else None,
        "total_tokens": usage.total_tokens if usage else None,
    }, ensure_ascii=False))
    return resp.model_dump()
