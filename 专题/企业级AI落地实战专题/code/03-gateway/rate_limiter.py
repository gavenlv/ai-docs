# -*- coding: utf-8 -*-
"""滑动窗口限流器（纯标准库 deque 实现）。

企业网关限流语义:
- 按 key 限流(如 "biz:support" / "user:10086"), 单位时间窗口内最多 max_requests 次;
- 超过返回 429 + retry_after(还需等待多少秒);
- 滑动窗口比固定窗口更平滑, 不会在窗口边界出现突发。

运行: python rate_limiter.py
"""
from __future__ import annotations

import time
from collections import deque
from typing import Deque, Dict, Tuple


class SlidingWindowLimiter:
    """滑动窗口限流: 记录每个 key 在窗口内的调用时间戳队列。"""

    def __init__(self, max_requests: int = 60, window_seconds: int = 60) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, Deque[float]] = {}

    def acquire(self, key: str) -> Tuple[bool, Dict]:
        """尝试获取一次调用额度。

        返回 (是否放行, info):
          - 放行: {"allowed": True}
          - 拒绝: {"allowed": False, "retry_after": 秒, "current": 当前窗口次数}
        """
        now = time.time()
        q = self._hits.setdefault(key, deque())
        # 清理窗口外的旧时间戳
        while q and q[0] <= now - self.window_seconds:
            q.popleft()
        if len(q) >= self.max_requests:
            retry_after = max(1, int(q[0] + self.window_seconds - now) + 1)
            return False, {"allowed": False, "retry_after": retry_after,
                           "current": len(q)}
        q.append(now)
        return True, {"allowed": True, "current": len(q)}


class TokenBucketLimiter:
    """令牌桶限流: 允许一定程度的突发(burst), 按速率持续补充令牌。"""

    def __init__(self, rate_per_second: float = 10.0, burst: int = 20) -> None:
        self.rate = rate_per_second          # 每秒补充令牌数
        self.burst = burst                   # 桶容量
        self._tokens: Dict[str, float] = {}  # key -> 当前令牌数
        self._last: Dict[str, float] = {}    # key -> 上次补充时间

    def acquire(self, key: str) -> Tuple[bool, Dict]:
        now = time.time()
        last = self._last.get(key, now)
        self._tokens[key] = min(self.burst,
                                self._tokens.get(key, self.burst)
                                + (now - last) * self.rate)
        self._last[key] = now
        if self._tokens[key] >= 1:
            self._tokens[key] -= 1
            return True, {"allowed": True}
        return False, {"allowed": False, "retry_after": 1}


def demo() -> None:
    print("=" * 60)
    print("限流演示: 滑动窗口 (5次/60s)")
    print("=" * 60)
    rl = SlidingWindowLimiter(max_requests=5, window_seconds=60)
    for i in range(6):
        ok, info = rl.acquire("biz:support")
        if ok:
            print(f"请求{i}: 允许 (当前窗口 {info['current']}/5)")
        else:
            print(f"请求{i}: 拒绝(429), {info['retry_after']}s 后重试")

    print()
    print("令牌桶演示: 每秒10个, 容量20 (允许突发)")
    tb = TokenBucketLimiter(rate_per_second=10.0, burst=20)
    ok_cnt = sum(1 for _ in range(25) if tb.acquire("biz:support")[0])
    print(f"25 个突发请求, 放行 {ok_cnt} 个 (桶容量20, 超过部分被限)")


if __name__ == "__main__":
    demo()
