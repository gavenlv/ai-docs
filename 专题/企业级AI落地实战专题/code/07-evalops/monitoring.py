"""
monitoring.py — 可观测性示例（第 07 章配套代码）

功能：
  1. 结构化请求日志（request_id + 模型 + token + 耗时）
  2. 简单 Trace：记录 检索/生成 两个 span 的耗时
  3. 指标聚合：QPS、平均延迟、错误率、成本（按模型单价估算）
  4. 成本看板输出：按业务线/模型拆分 token 与费用

用法：
  python monitoring.py          # 运行演示（模拟一批请求）

环境：
  Python 3.9+，纯标准库，离线可运行
"""
from __future__ import annotations

import json
import random
import time
import uuid
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List

# ---------------------------------------------------------------------------
# 1. 结构化日志 + Trace
# ---------------------------------------------------------------------------

# 模型单价（元 / 1K tokens）— 示例值（假数据），实际以供应商报价为准
MODEL_PRICE = {
    "deepseek-chat": {"input": 0.001, "output": 0.002},        # 假数据：示例单价
    "deepseek-reasoner": {"input": 0.004, "output": 0.016},    # 假数据：示例单价
}


@dataclass
class Span:
    name: str
    start: float
    end: float = 0.0

    def duration_ms(self) -> float:
        return round((self.end - self.start) * 1000, 1)

    def close(self) -> None:
        self.end = time.time()


@dataclass
class Trace:
    request_id: str
    user_id: str
    spans: List[Span] = field(default_factory=list)

    def add_span(self, name: str) -> Span:
        s = Span(name=name, start=time.time())
        self.spans.append(s)
        return s


@dataclass
class RequestLog:
    request_id: str
    user_id: str
    business_line: str
    model: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    ok: bool
    error: str = ""
    trace: Trace = None  # type: ignore

    def cost(self) -> float:
        p = MODEL_PRICE.get(self.model, {"input": 0.001, "output": 0.002})
        return round(p["input"] * self.input_tokens / 1000
                     + p["output"] * self.output_tokens / 1000, 6)


# ---------------------------------------------------------------------------
# 2. 指标聚合
# ---------------------------------------------------------------------------


class MetricsCollector:
    """内存版指标聚合；生产环境换 Prometheus 客户端 / 时序库。"""

    def __init__(self) -> None:
        self.logs: List[RequestLog] = []
        self._start = time.time()

    def record(self, log: RequestLog) -> None:
        self.logs.append(log)

    def summarize(self) -> Dict[str, object]:
        n = len(self.logs)
        if n == 0:
            return {}
        ok_n = sum(1 for l in self.logs if l.ok)
        total_cost = round(sum(l.cost() for l in self.logs), 4)
        avg_latency = round(sum(l.latency_ms for l in self.logs) / n, 1)
        p95 = sorted(l.latency_ms for l in self.logs)[int(n * 0.95) - 1]
        return {
            "window_seconds": round(time.time() - self._start, 1),
            "requests": n,
            "qps": round(n / (time.time() - self._start), 2),
            "avg_latency_ms": avg_latency,
            "p95_latency_ms": p95,
            "error_rate": round(1 - ok_n / n, 4),
            "total_cost_yuan": total_cost,
        }

    def cost_board(self) -> str:
        """成本看板：按 业务线 × 模型 拆分 token 与费用。"""
        agg: Dict[str, Dict] = defaultdict(
            lambda: {"input_tokens": 0, "output_tokens": 0, "cost": 0.0})
        for l in self.logs:
            k = f"{l.business_line} / {l.model}"
            agg[k]["input_tokens"] += l.input_tokens
            agg[k]["output_tokens"] += l.output_tokens
            agg[k]["cost"] += l.cost()
        lines = ["\n== 成本看板（按业务线 × 模型）==",
                 f"{'业务线 / 模型':<28}{'输入token':>12}{'输出token':>12}{'费用(元)':>12}"]
        for k, v in sorted(agg.items()):
            lines.append(f"{k:<28}{v['input_tokens']:>12}{v['output_tokens']:>12}"
                         f"{v['cost']:>12.4f}")
        return "\n".join(lines)


# ---------------------------------------------------------------------------
# 3. 模拟业务请求（演示）
# ---------------------------------------------------------------------------


def simulate_qa(col: MetricsCollector, n: int = 20, seed: int = 42) -> None:
    """模拟 n 条"制度问答/工单助手"请求，生成日志 + Trace + 指标。"""
    rng = random.Random(seed)
    business = ["制度问答", "工单助手"]
    models = ["deepseek-chat", "deepseek-reasoner"]
    for _ in range(n):
        req_id = uuid.uuid4().hex[:12]
        trace = Trace(request_id=req_id, user_id=f"u{rng.randint(1, 50)}")
        span_retr = trace.add_span("retrieval")
        time.sleep(0.001 * rng.randint(1, 6))      # 模拟检索耗时
        span_retr.close()
        span_llm = trace.add_span("llm_generate")
        time.sleep(0.005 * rng.randint(2, 20))     # 模拟生成耗时
        span_llm.close()
        ok = rng.random() > 0.06                   # 6% 概率模拟报错
        log = RequestLog(
            request_id=req_id,
            user_id=trace.user_id,
            business_line=rng.choice(business),
            model=rng.choice(models),
            input_tokens=rng.randint(200, 1200),
            output_tokens=rng.randint(80, 600),
            latency_ms=round((span_llm.end - span_retr.start) * 1000, 1),
            ok=ok,
            error="" if ok else "timeout after 30s",
            trace=trace,
        )
        col.record(log)
        # 日志行（生产走集中日志，如 ELK）
        print(json.dumps({
            "ts": datetime.now().isoformat(timespec="seconds"),
            "level": "INFO" if ok else "ERROR",
            "request_id": req_id,
            "user_id": trace.user_id,
            "model": log.model,
            "input_tokens": log.input_tokens,
            "output_tokens": log.output_tokens,
            "latency_ms": log.latency_ms,
            "spans": {s.name: f"{s.duration_ms()}ms" for s in trace.spans},
            "ok": ok,
            "error": log.error,
        }, ensure_ascii=False))


def main() -> None:
    print("== monitoring.py 演示：日志 + Trace + 指标 + 成本看板 ==")
    col = MetricsCollector()
    simulate_qa(col, n=20)
    print("\n== 指标汇总 ==")
    print(json.dumps(col.summarize(), ensure_ascii=False, indent=2))
    print(col.cost_board())


if __name__ == "__main__":
    main()
