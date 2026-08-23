# -*- coding: utf-8 -*-
"""成本统计看板 + 预算告警（纯标准库）。

- record(): 每次网关调用后记录 usage → 按单价折算成本;
- report(): 输出本月看板: 按模型 / 按业务线聚合;
- alert_if_over(): 预算使用率超阈值(默认80%)预警, 超100%建议熔断/降级。

运行: python cost_tracker.py
"""
from __future__ import annotations

from typing import Dict, Tuple


# 单价(元/百万token), 与 router.PROVIDERS 保持一致(演示用)
PRICES: Dict[str, Tuple[float, float]] = {
    "deepseek-chat":     (2, 8),
    "deepseek-reasoner": (4, 16),
    "qwen-max":          (20, 60),
    "gpt-4o":            (45, 135),
}


class CostTracker:
    """按业务线聚合成本, 支持月度预算告警。"""

    def __init__(self, monthly_budget: float = 100.0,
                 alert_threshold: float = 0.8) -> None:
        self.monthly_budget = monthly_budget
        self.alert_threshold = alert_threshold
        self._by_model: Dict[str, float] = {}
        self._by_biz: Dict[str, float] = {}
        self._tokens: Dict[str, int] = {}   # model -> total_tokens

    def record(self, model: str, prompt_tokens: int, completion_tokens: int,
               biz: str = "general", cache_hit: bool = False) -> float:
        """记录一次调用, 返回折算成本(元)。缓存命中成本记为 0。"""
        if cache_hit:
            cost = 0.0
        else:
            pin, pout = PRICES.get(model, (10.0, 30.0))  # 未知模型按默认单价
            cost = (prompt_tokens / 1_000_000 * pin
                    + completion_tokens / 1_000_000 * pout)
        self._by_model[model] = self._by_model.get(model, 0.0) + cost
        self._by_biz[biz] = self._by_biz.get(biz, 0.0) + cost
        self._tokens[model] = self._tokens.get(model, 0) + prompt_tokens + completion_tokens
        return cost

    @property
    def total(self) -> float:
        return sum(self._by_model.values())

    def report(self) -> None:
        used_pct = self.total / self.monthly_budget
        print("=" * 60)
        print(f"本月成本看板 (预算 ¥{self.monthly_budget:.2f}, "
              f"已用 ¥{self.total:.4f}, {used_pct * 100:.1f}%)")
        print("=" * 60)
        print("按模型:")
        for m in sorted(self._by_model, key=lambda k: -self._by_model[k]):
            print(f"  {m:<20} ¥{self._by_model[m]:<12.4f} "
                  f"(tokens: {self._tokens.get(m, 0)})")
        print("按业务线:")
        for b in sorted(self._by_biz, key=lambda k: -self._by_biz[k]):
            print(f"  {b:<20} ¥{self._by_biz[b]:.4f}")

    def alert_if_over(self) -> None:
        used_pct = self.total / self.monthly_budget
        if used_pct >= 1.0:
            print(f"[cost] ⚠ 预算已超支! ({used_pct * 100:.0f}%) "
                  f"建议: 熔断高消费模型 / 强制降级到小模型")
        elif used_pct >= self.alert_threshold:
            print(f"[cost] ⚠ 预算使用率 {used_pct * 100:.0f}% ≥ "
                  f"{self.alert_threshold * 100:.0f}% 阈值, 预警业务线负责人")
        else:
            print(f"[cost] 预算使用率 {used_pct * 100:.1f}%, 正常")


def demo() -> None:
    ct = CostTracker(monthly_budget=100.0, alert_threshold=0.8)
    # 模拟一个月的调用(随机性由调用方决定, 这里用固定样例)
    for i in range(200):
        ct.record("deepseek-chat", prompt_tokens=900, completion_tokens=400,
                  biz="support")
    for i in range(30):
        ct.record("qwen-max", prompt_tokens=1500, completion_tokens=600,
                  biz="legal")
    ct.record("gpt-4o", prompt_tokens=800, completion_tokens=300, biz="legal")
    ct.record("deepseek-chat", prompt_tokens=0, completion_tokens=0,
              biz="support", cache_hit=True)   # 缓存命中不计费
    ct.report()
    ct.alert_if_over()

    print()
    print("--- 阈值告警演示(预算调小) ---")
    ct2 = CostTracker(monthly_budget=1.0, alert_threshold=0.8)
    ct2.record("gpt-4o", prompt_tokens=10_000, completion_tokens=5_000, biz="legal")
    ct2.alert_if_over()


if __name__ == "__main__":
    demo()
