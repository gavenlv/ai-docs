# 知识模块/17-LLMOps与AI工程化/code/telemetry.py
"""最小可观测性：把每次请求的 Trace 写入本地 JSONL。

生产建议：自建埋点先跑通数据格式，之后迁移到 Langfuse/LangSmith 时
只需改 _flush 为 SDK 上报，业务代码零改动。
"""
import json
import time
import uuid
from contextlib import contextmanager

TRACE_FILE = "traces.jsonl"


class Telemetry:
    def __init__(self):
        self.traces = []

    @contextmanager
    def span(self, name, trace_id=None):
        trace_id = trace_id or uuid.uuid4().hex
        start = time.time()
        span = {"trace_id": trace_id, "span": name, "start_ts": start}
        try:
            yield span
            span["status"] = "ok"
        except Exception as e:
            span["status"] = "error"
            span["error"] = str(e)
            raise
        finally:
            span["duration_ms"] = round((time.time() - start) * 1000, 2)
            self.traces.append(span)
            self._flush(span)

    def _flush(self, span):
        with open(TRACE_FILE, "a", encoding="utf-8") as f:
            f.write(json.dumps(span, ensure_ascii=False) + "\n")


t = Telemetry()

if __name__ == "__main__":
    # 模拟一次 RAG 请求的链路
    with t.span("rag:retrieve"):
        time.sleep(0.03)
    with t.span("llm:generate"):
        time.sleep(0.1)
    print("已写入", TRACE_FILE)
    for line in open(TRACE_FILE, encoding="utf-8"):
        print(line.strip())
