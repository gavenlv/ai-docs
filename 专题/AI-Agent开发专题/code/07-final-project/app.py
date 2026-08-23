# 专题/AI-Agent开发专题/code/07-final-project/app.py
"""企业知识助手 · FastAPI 入口（产品化服务）。

接口：
- POST /chat           非流式问答（返回答案 / 来源 / trace / usage）
- POST /chat/stream    SSE 流式问答（打字机效果）
- GET  /health         健康检查（无 Key 也可用）
- GET  /metrics        观测指标（计数器 + 耗时直方图 + 最近 trace）
- POST /eval           触发评估门禁（默认 mock 离线模式）

启动：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    uvicorn app:app --port 8000

无 Key 时服务仍可启动，/health、/metrics 可用；/chat 返回 503 提示。
"""
import json

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field

from agent import KnowledgeAgent     # 编排核心（复用前 6 章）
from monitoring import monitor       # 观测（第 06 章思路）
import eval_runner                   # 评估门禁（第 05 章思路）

app = FastAPI(title="企业知识助手 Agent", version="1.0.0",
              description="整合前 6 章能力的企业级 Agent 综合项目")

_agent = KnowledgeAgent()            # 单例：进程内共享会话记忆与观测


class ChatRequest(BaseModel):
    session_id: str = "default"
    message: str = Field(..., min_length=1, max_length=4000)


class EvalRequest(BaseModel):
    mock: bool = True                # 默认离线，避免误触发真实调用
    limit: int | None = None


@app.get("/health")
def health():
    return {"status": "ok", "service": "knowledge-agent", "version": "1.0.0"}


@app.post("/chat")
def chat(req: ChatRequest):
    """非流式问答。"""
    try:
        result = _agent.run(req.session_id, req.message)
    except RuntimeError as e:        # 缺 Key / 模型调用失败
        raise HTTPException(503, str(e))
    return result


@app.post("/chat/stream")
def chat_stream(req: ChatRequest):
    """SSE 流式问答：data: {json}\n\n 逐块推送，最后 [DONE]。"""
    def gen():
        try:
            for chunk in _agent.stream(req.session_id, req.message):
                yield f"data: {json.dumps(chunk, ensure_ascii=False)}\n\n"
        except RuntimeError as e:
            yield f"data: {json.dumps({'type': 'error', 'message': str(e)}, ensure_ascii=False)}\n\n"
        yield "data: [DONE]\n\n"
    return StreamingResponse(gen(), media_type="text/event-stream")


@app.get("/metrics")
def metrics():
    """观测大盘（JSON 版）：计数器 + 耗时直方图 + 最近链路。"""
    snap = monitor.metrics.snapshot()
    snap["traces_recent"] = monitor.tracer.recent(10)
    snap["sessions_active"] = len(_agent.sessions)
    return snap


@app.post("/eval")
def eval_endpoint(req: EvalRequest):
    """触发评估门禁：评估集不达标不放行（gate=PASS/FAIL）。"""
    report = eval_runner.run_gate(mock=req.mock, limit=req.limit)
    return {"gate": report["gate"], "success_rate": report["success_rate"],
            "avg_scores": report["avg_scores"], "total": report["total"],
            "failed_cases": report["failed_cases"]}
