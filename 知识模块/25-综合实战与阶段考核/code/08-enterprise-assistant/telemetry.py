# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/telemetry.py
"""全链路埋点：Langfuse 上报（自托管）。结构同 05 章自建版，仅改上报端。"""
import os
import time
import uuid
from contextlib import contextmanager

from langfuse import Langfuse

LANGFUSE = Langfuse(
    public_key=os.getenv("LANGFUSE_PK", "pk-xxx"),
    secret_key=os.getenv("LANGFUSE_SK", "sk-xxx"),
    host=os.getenv("LANGFUSE_HOST", "http://localhost:3000"),
)


def trace_request(func):
    """装饰器：把每次请求包成一条 Langfuse trace。"""
    def wrapper(*args, **kwargs):
        trace_id = uuid.uuid4().hex
        t0 = time.time()
        try:
            result = func(*args, **kwargs)
            status = "ok"
        except Exception as e:
            result = str(e)
            status = "error"
            raise
        finally:
            LANGFUSE.trace(
                id=trace_id, name="chat",
                metadata={"latency_ms": round((time.time() - t0) * 1000, 2),
                          "status": status},
                output=result,
            )
        return result
    return wrapper


@contextmanager
def span(trace_id, name, **attrs):
    """在 trace 下记录子步骤（检索/生成/工具调用）。"""
    start = time.time()
    try:
        yield
    finally:
        LANGFUSE.span(
            trace_id=trace_id, name=name,
            metadata={"duration_ms": round((time.time() - start) * 1000, 2),
                      **attrs},
        )
