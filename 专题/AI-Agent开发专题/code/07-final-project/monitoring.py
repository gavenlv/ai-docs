# 专题/AI-Agent开发专题/code/07-final-project/monitoring.py
"""Trace 与 Metrics 的轻量封装（思路对齐第 06 章「可观测性」）。

说明：第 06 章工程化代码与本目录并行开发，为避免脆弱依赖，这里
内置最小实现——span 上下文（一次 Agent 任务 = 一条完整链路，输出
JSON）、计数器与耗时直方图。第 06 章就绪后，可把本文件替换为
sys.path 引入其 trace/metrics 模块（接口保持一致即可无缝切换）。

用法：
    from monitoring import monitor
    tid = monitor.tracer.start_trace("agent")
    monitor.tracer.start_span(tid, "llm.generate")
    ... 
    monitor.tracer.end_span(tid)
    monitor.tracer.end_trace(tid)
    monitor.metrics.incr("chat.requests")
    monitor.metrics.observe("chat.latency_ms", 850)
    print(monitor.metrics.snapshot())
"""
import time
import uuid
from typing import Any, Dict, List, Optional


class Tracer:
    """极简 Trace：span 栈式上下文 + JSON 链路导出。"""

    def __init__(self) -> None:
        self._stack: Dict[str, List[dict]] = {}   # trace_id -> span 栈
        self._traces: Dict[str, dict] = {}        # trace_id -> 根 span

    def start_trace(self, name: str = "agent", **attrs) -> str:
        """开启一条新链路，返回 trace_id。"""
        trace_id = uuid.uuid4().hex[:12]
        root = {"span": name, "start": time.time(), "attrs": dict(attrs),
                "children": []}
        self._stack[trace_id] = [root]
        self._traces[trace_id] = root
        return trace_id

    def start_span(self, trace_id: str, name: str, **attrs) -> None:
        """压入一个子 span（挂到当前栈顶下）。"""
        stack = self._stack.get(trace_id)
        if not stack:
            return
        stack.append({"span": name, "start": time.time(),
                      "attrs": dict(attrs), "children": []})

    def end_span(self, trace_id: str, **attrs) -> None:
        """弹出栈顶子 span，补充耗时与属性后挂到父级 children。"""
        stack = self._stack.get(trace_id)
        if not stack or len(stack) < 2:
            return
        span = stack.pop()
        span["duration_ms"] = round((time.time() - span["start"]) * 1000, 1)
        span["attrs"].update(attrs)
        stack[-1]["children"].append(span)

    def end_trace(self, trace_id: str) -> dict:
        """结束链路：根 span 补齐耗时，返回完整 JSON 链路。"""
        stack = self._stack.pop(trace_id, None)
        if not stack:
            return {}
        root = stack[0]
        root["duration_ms"] = round((time.time() - root["start"]) * 1000, 1)
        root["trace_id"] = trace_id
        self._traces[trace_id] = root
        return root

    def get(self, trace_id: str) -> dict:
        """按 trace_id 取链路（未结束的链路返回当前快照）。"""
        return self._traces.get(trace_id, {})

    def recent(self, limit: int = 10) -> List[dict]:
        """最近 N 条链路（/metrics 展示用）。"""
        return [self._traces[k] for k in list(self._traces)[-limit:]]


class Metrics:
    """内存指标：计数器 + 耗时直方图（min/max/avg/count）。"""

    def __init__(self) -> None:
        self._counters: Dict[str, int] = {}
        self._histograms: Dict[str, Dict[str, float]] = {}

    def incr(self, name: str, value: int = 1) -> None:
        self._counters[name] = self._counters.get(name, 0) + value

    def observe(self, name: str, value: float) -> None:
        h = self._histograms.setdefault(
            name, {"count": 0, "sum": 0.0, "min": None, "max": None})
        h["count"] += 1
        h["sum"] += value
        h["min"] = value if h["min"] is None else min(h["min"], value)
        h["max"] = value if h["max"] is None else max(h["max"], value)
        h["avg"] = round(h["sum"] / h["count"], 2)

    def snapshot(self) -> dict:
        out = {"counters": dict(self._counters), "histograms": {}}
        for k, h in self._histograms.items():
            out["histograms"][k] = {
                kk: (round(vv, 2) if isinstance(vv, float) else vv)
                for kk, vv in h.items()}
        return out


class Monitoring:
    """门面：Trace + Metrics 单一入口，全局单例。"""

    def __init__(self) -> None:
        self.tracer = Tracer()
        self.metrics = Metrics()


monitor = Monitoring()


if __name__ == "__main__":
    tid = monitor.tracer.start_trace("demo")
    monitor.tracer.start_span(tid, "retrieve")
    time.sleep(0.01)
    monitor.tracer.end_span(tid, hits=3)
    monitor.metrics.incr("chat.requests")
    monitor.metrics.observe("chat.latency_ms", 850)
    monitor.metrics.observe("chat.latency_ms", 1200)
    print("trace:", monitor.tracer.end_trace(tid))
    print("metrics:", monitor.metrics.snapshot())
