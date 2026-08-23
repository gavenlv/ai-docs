# 专题/AI-Agent开发专题/code/06-observability/trace.py
"""轻量 Trace：一次 Agent 任务 = 一条完整链路。

核心概念（与 OpenTelemetry 同思路，但不引入外部依赖）：
- Span：一次可观测的最小工作单元（模型调用 / 工具调用 / 状态迁移）
- Trace：一棵由 Span 组成的树，trace_id 标识整条链路
- 用 contextvars 保存"当前 Span"，子 Span 自动挂在父 Span 下

类比：Trace 是"一次任务的完整病历"，Span 是"其中一项检查"。

用法：
    tracer = Tracer("agent_task")
    with tracer.span("llm.chat", kind="llm", model="deepseek-chat"):
        ...
    print(tracer.export_json())
"""
import json
import time
import uuid
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Dict, Iterator, List, Optional

# 当前活动 Span（contextvars 保证并发/异步环境下互不串扰）
_current_span: ContextVar[Optional["Span"]] = ContextVar("current_span", default=None)


class Span:
    """一个可观测的工作单元。"""

    def __init__(self, name: str, kind: str = "internal",
                 trace_id: Optional[str] = None, parent: Optional["Span"] = None,
                 **attributes: Any):
        self.name = name
        self.kind = kind              # llm / tool / state / root / internal
        self.trace_id = trace_id or uuid.uuid4().hex[:16]
        self.parent = parent
        self.span_id = uuid.uuid4().hex[:8]
        self.attributes: Dict[str, Any] = dict(attributes)
        self.children: List["Span"] = []
        self.start_ns = time.perf_counter_ns()
        self.end_ns: Optional[int] = None
        self.status = "ok"            # ok / error
        self.error: Optional[str] = None

    # ---- 生命周期 ----
    def start(self) -> None:
        _current_span.set(self)

    def finish(self, status: str = "ok", error: Optional[str] = None, **extra: Any) -> None:
        self.end_ns = time.perf_counter_ns()
        self.status = status
        self.error = error
        self.attributes.update(extra)
        if self.parent is not None:   # 结束子 Span 后恢复父 Span 为当前
            _current_span.set(self.parent)

    @property
    def duration_ms(self) -> float:
        end = self.end_ns or time.perf_counter_ns()
        return round((end - self.start_ns) / 1e6, 2)

    # ---- 序列化 ----
    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "kind": self.kind,
            "span_id": self.span_id,
            "parent_span_id": self.parent.span_id if self.parent else None,
            "status": self.status,
            "error": self.error,
            "duration_ms": self.duration_ms,
            "attributes": self.attributes,
            "children": [c.to_dict() for c in self.children],
        }


class Tracer:
    """Trace 管理器：创建根 Span，并支持嵌套子 Span。"""

    def __init__(self, name: str = "agent_task", **root_attributes: Any):
        self.root = Span(name=name, kind="root", **root_attributes)
        self.root.start()

    @contextmanager
    def span(self, name: str, kind: str = "internal", **attributes: Any) -> Iterator[Span]:
        """开启一个子 Span（自动挂在当前 Span 下，异常自动标记 error）。"""
        parent = _current_span.get() or self.root
        span = Span(name=name, kind=kind, trace_id=self.root.trace_id,
                    parent=parent, **attributes)
        parent.children.append(span)
        span.start()
        try:
            yield span
        except Exception as e:
            span.finish(status="error", error=f"{type(e).__name__}: {e}")
            raise
        else:
            span.finish()

    def export_json(self, pretty: bool = True) -> str:
        """把整条链路导出为 JSON。"""
        data = {"trace_id": self.root.trace_id, "root": self.root.to_dict()}
        return json.dumps(data, ensure_ascii=False, indent=2 if pretty else None)


def demo() -> str:
    """演示：模型调用 + 工具调用 + 状态迁移嵌套成一条链路。"""
    tracer = Tracer("chat_task", user="alice", biz="demo")

    with tracer.span("state.transition", kind="state",
                     from_state="idle", to_state="running"):
        pass

    with tracer.span("tool.calc", kind="tool", tool="calculator", args="12*34") as tool_span:
        time.sleep(0.01)                              # 模拟工具执行耗时
        tool_span.attributes["result"] = 408

    with tracer.span("llm.chat", kind="llm", model="deepseek-chat",
                     prompt_tokens=128, completion_tokens=64):
        time.sleep(0.02)                              # 模拟模型调用耗时

    with tracer.span("state.transition", kind="state",
                     from_state="running", to_state="done"):
        pass

    return tracer.export_json()


if __name__ == "__main__":
    print(demo())
