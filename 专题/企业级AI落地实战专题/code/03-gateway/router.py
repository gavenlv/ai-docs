# -*- coding: utf-8 -*-
"""模型注册表 + 路由策略 + 降级链 + 简易熔断。

纯标准库实现，用于演示企业级网关的「多模型路由与降级」：
- 配置式模型注册表：单价(元/百万token) / 能力标签 / 健康状态
- route(): 按业务线 + 能力标签 + 策略(成本优先/能力优先) 选模型
- fallback_chain(): 主模型失败后的降级链
- 熔断: 连续失败达到阈值后自动绕过该模型, 30s 后半开恢复

运行: python router.py
"""
from __future__ import annotations

import time
from typing import Dict, List, Optional, Set


# 模型注册表: name -> 元信息 (价格为 元/百万 token, 参考公开价格, 演示用)
PROVIDERS: Dict[str, Dict] = {
    "deepseek-chat": {
        "price_in": 2, "price_out": 8,
        "tags": {"fast", "cheap", "summary", "zh"},
        "health": True,
    },
    "deepseek-reasoner": {
        "price_in": 4, "price_out": 16,
        "tags": {"reasoning", "zh"},
        "health": True,
    },
    "qwen-max": {
        "price_in": 20, "price_out": 60,
        "tags": {"strong", "zh", "summary"},
        "health": True,
    },
    "gpt-4o": {
        "price_in": 45, "price_out": 135,
        "tags": {"strong", "en", "multilingual"},
        "health": True,
    },
}

# 业务线 -> 可用模型白名单(不在此列的模型禁止路由)
BIZ_ALLOWLIST: Dict[str, Set[str]] = {
    "support": {"deepseek-chat", "deepseek-reasoner", "qwen-max"},
    "legal":   {"qwen-max", "gpt-4o", "deepseek-chat"},
    "general": set(PROVIDERS.keys()),
}

CIRCUIT_FAIL_THRESHOLD = 2      # 连续失败 2 次触发熔断
CIRCUIT_COOLDOWN_SECONDS = 30   # 熔断窗口 30s


class Router:
    """模型路由器：按策略选模型 + 维护健康状态 + 生成降级链。"""

    def __init__(self) -> None:
        self._fail_count: Dict[str, int] = {}   # 连续失败计数
        self._open_until: Dict[str, float] = {}  # 熔断截止时间

    # ---------- 健康状态 ----------
    def is_healthy(self, model: str) -> bool:
        """模型健康 = 注册表 health 且未处于熔断窗口内。"""
        cfg = PROVIDERS.get(model)
        if not cfg or not cfg["health"]:
            return False
        if model in self._open_until and time.time() < self._open_until[model]:
            return False
        return True

    def mark_failure(self, model: str) -> None:
        """调用失败: 连续失败计数 +1, 达到阈值即熔断。"""
        self._fail_count[model] = self._fail_count.get(model, 0) + 1
        if self._fail_count[model] >= CIRCUIT_FAIL_THRESHOLD:
            self._open_until[model] = time.time() + CIRCUIT_COOLDOWN_SECONDS
            print(f"[router] {model} 连续失败{self._fail_count[model]}次→熔断"
                  f"{CIRCUIT_COOLDOWN_SECONDS}s, 自动绕过")

    def mark_success(self, model: str) -> None:
        """调用成功: 清零连续失败计数, 关闭熔断。"""
        self._fail_count[model] = 0
        self._open_until.pop(model, None)

    # ---------- 路由 ----------
    def route(self, biz: str, tags: Optional[Set[str]] = None,
              prefer: str = "cost") -> Optional[str]:
        """按业务线白名单 + 标签 + 策略选模型。

        prefer: "cost"=成本优先(最便宜的健康模型) / "capability"=能力优先(价格最高)
        """
        tags = tags or set()
        allow = BIZ_ALLOWLIST.get(biz, BIZ_ALLOWLIST["general"])
        candidates = [
            m for m in allow
            if self.is_healthy(m) and (not tags or tags & PROVIDERS[m]["tags"])
        ]
        if not candidates:
            print(f"[router] 业务线 {biz} 无可用模型 (tags={tags or '任意'})")
            return None
        # 成本优先取 price_in 最小, 能力优先取 price_in 最大
        key = (lambda m: PROVIDERS[m]["price_in"]) if prefer == "cost" \
            else (lambda m: -PROVIDERS[m]["price_in"])
        chosen = min(candidates, key=key)
        print(f"[router] 业务线 {biz} 路由: {chosen} "
              f"({'成本优先, 单价最低' if prefer == 'cost' else '能力优先'})")
        return chosen

    def fallback_chain(self, model: str) -> List[str]:
        """主模型失败后的降级链: 全量健康模型按价格从低到高, 不含主模型本身。"""
        chain = [m for m in PROVIDERS if m != model and self.is_healthy(m)]
        chain.sort(key=lambda m: PROVIDERS[m]["price_in"])
        print(f"[router] {model} 降级链: {chain}")
        return chain

    def list_providers(self) -> List[str]:
        return sorted(PROVIDERS.keys())


def demo() -> None:
    print("=" * 60)
    print("Router 演示: 路由 / 降级链 / 熔断")
    print("=" * 60)
    router = Router()

    # 1) 简单任务: 成本优先 → 最便宜
    router.route(biz="support", tags={"summary"})
    # 2) 复杂任务: 能力优先
    router.route(biz="legal", tags={"strong"}, prefer="capability")
    # 3) 降级链
    router.fallback_chain("qwen-max")
    # 4) 熔断: qwen-max 连续失败 2 次
    router.mark_failure("qwen-max")
    router.mark_failure("qwen-max")
    router.route(biz="legal", tags={"strong"}, prefer="capability")
    # 5) 半开恢复
    router.mark_success("gpt-4o")
    print("[router] 熔断窗口过后/成功调用 → 自动恢复")


if __name__ == "__main__":
    demo()
