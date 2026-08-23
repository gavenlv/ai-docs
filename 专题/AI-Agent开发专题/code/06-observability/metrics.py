# 专题/AI-Agent开发专题/code/06-observability/metrics.py
"""进程内指标：计数 / 耗时直方图，Prometheus 文本格式导出。

- Counter：单调递增计数（请求数、错误数、Token 数）
- Histogram：耗时分布（可算 p50 / p90 / p99、均值）
- 指标可带 labels（如 provider、endpoint），支持按维度聚合
- to_prometheus()：输出标准 Prometheus 文本格式，可直接被抓取

说明：教学用无依赖实现；生产建议直接使用官方 prometheus-client 库
（本文件的接口设计与其一致，迁移成本极低）。

用法：
    m = Metrics()
    c = m.counter("agent_http_requests_total", "HTTP 请求总数")
    c.inc(provider="deepseek")
    print(m.to_prometheus())
"""
import math
import threading
from collections import defaultdict
from typing import Any, Dict, List, Optional, Tuple

# 直方图桶边界（秒）：覆盖 5ms ~ 60s
BUCKETS = [0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0]


def _fmt_labels(labels: Dict[str, Any]) -> str:
    """把 labels dict 格式化为 Prometheus 的 {k="v",...} 片段。"""
    if not labels:
        return ""
    inner = ",".join(f'{k}="{v}"' for k, v in sorted(labels.items()))
    return "{" + inner + "}"


class Counter:
    """单调递增计数器。"""

    def __init__(self, name: str, help_text: str):
        self.name = name
        self.help = help_text
        self._values: Dict[Tuple, float] = defaultdict(float)
        self._lock = threading.Lock()

    def inc(self, amount: float = 1.0, **labels: Any) -> None:
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._values[key] += amount

    def get(self, **labels: Any) -> float:
        return self._values.get(tuple(sorted(labels.items())), 0.0)

    def to_prometheus(self) -> str:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} counter"]
        metric = self.name if self.name.endswith("_total") else f"{self.name}_total"
        for key, val in sorted(self._values.items()):
            lines.append(f"{metric}{_fmt_labels(dict(key))} {val:g}")
        return "\n".join(lines)


class Histogram:
    """耗时直方图：分桶累计 + sum + count + 样本（用于精确分位数）。"""

    def __init__(self, name: str, help_text: str, buckets: Optional[List[float]] = None):
        self.name = name
        self.help = help_text
        self.buckets = buckets or BUCKETS
        self._counts: Dict[Tuple, Dict[int, int]] = defaultdict(lambda: defaultdict(int))
        self._sums: Dict[Tuple, float] = defaultdict(float)
        self._n: Dict[Tuple, int] = defaultdict(int)
        self._samples: Dict[Tuple, List[float]] = defaultdict(list)
        self._lock = threading.Lock()

    def observe(self, value: float, **labels: Any) -> None:
        key = tuple(sorted(labels.items()))
        with self._lock:
            self._n[key] += 1
            self._sums[key] += value
            self._samples[key].append(value)
            # 每个样本只计入第一个满足的桶（区间独立计数），
            # 导出时 cum 累加得到 Prometheus 的 le 累计语义
            for idx, b in enumerate(self.buckets):
                if value <= b:
                    self._counts[key][idx] += 1
                    break

    def quantile(self, q: float, **labels: Any) -> Optional[float]:
        """近似分位数（最近秩法）。"""
        samples = sorted(self._samples[tuple(sorted(labels.items()))])
        if not samples:
            return None
        idx = min(len(samples) - 1, max(0, int(math.ceil(q * len(samples)) - 1)))
        return samples[idx]

    def avg(self, **labels: Any) -> Optional[float]:
        key = tuple(sorted(labels.items()))
        if not self._n[key]:
            return None
        return self._sums[key] / self._n[key]

    def to_prometheus(self) -> str:
        lines = [f"# HELP {self.name} {self.help}", f"# TYPE {self.name} histogram"]
        for key, counts in self._counts.items():
            label_str = _fmt_labels(dict(key))
            total = self._n[key]
            cum = 0
            for idx, b in enumerate(self.buckets):
                cum += counts.get(idx, 0)
                bucket_labels = dict(key)
                bucket_labels["le"] = b
                lines.append(f"{self.name}_bucket{_fmt_labels(bucket_labels)} {cum}")
            bucket_labels = dict(key)
            bucket_labels["le"] = "+Inf"
            lines.append(f"{self.name}_bucket{_fmt_labels(bucket_labels)} {total}")
            lines.append(f"{self.name}_sum{label_str} {self._sums[key]:.6f}")
            lines.append(f"{self.name}_count{label_str} {total}")
        return "\n".join(lines)


class Metrics:
    """指标注册表：按名字注册 Counter / Histogram（幂等）。"""

    def __init__(self):
        self._counters: Dict[str, Counter] = {}
        self._histograms: Dict[str, Histogram] = {}

    def counter(self, name: str, help_text: str) -> Counter:
        if name not in self._counters:
            self._counters[name] = Counter(name, help_text)
        return self._counters[name]

    def histogram(self, name: str, help_text: str,
                  buckets: Optional[List[float]] = None) -> Histogram:
        if name not in self._histograms:
            self._histograms[name] = Histogram(name, help_text, buckets)
        return self._histograms[name]

    def to_prometheus(self) -> str:
        parts = [c.to_prometheus() for c in self._counters.values()]
        parts += [h.to_prometheus() for h in self._histograms.values()]
        return "\n".join(parts)


if __name__ == "__main__":
    m = Metrics()
    req = m.counter("agent_http_requests_total", "Agent 网关 HTTP 请求总数")
    dur = m.histogram("agent_http_duration_seconds", "Agent 网关 HTTP 请求耗时（秒）")

    for i in range(200):
        req.inc(endpoint="/v1/chat/completions", provider="deepseek", code="200")
        dur.observe(0.001 + (i % 50) * 0.01, endpoint="/v1/chat/completions")
    req.inc(endpoint="/v1/chat/completions", provider="deepseek", code="429")

    print(m.to_prometheus())
    print()
    print("p50 =", dur.quantile(0.5, endpoint="/v1/chat/completions"))
    print("p90 =", dur.quantile(0.9, endpoint="/v1/chat/completions"))
    print("avg =", dur.avg(endpoint="/v1/chat/completions"))
