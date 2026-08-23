# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/gateway.py
"""网关：鉴权 / 限流 / 输入脱敏 / 注入检测（FastAPI 中间件能力）。"""
import re
import time
from collections import defaultdict

# ---------------- 鉴权（示意：静态 token，生产用 OAuth/JWT） ----------------
VALID_TOKENS = {"team_a": "sk-test-xxx"}


def verify_token(authorization: str) -> bool:
    return authorization == f"Bearer {VALID_TOKENS.get('team_a', '')}"


# ---------------- 限流：令牌桶简化版（每用户窗口计数） ----------------
_hits = defaultdict(list)


def rate_limit(user_id: str, limit: int = 30, window: int = 60):
    now = time.time()
    _hits[user_id] = [t for t in _hits[user_id] if now - t < window]
    if len(_hits[user_id]) >= limit:
        raise PermissionError("rate limited")
    _hits[user_id].append(now)


# ---------------- 输入脱敏：PII 替换为占位符 ----------------
PHONE = re.compile(r"1[3-9]\d{9}")
ID_CARD = re.compile(r"\d{17}[\dXx]")
BANK = re.compile(r"\d{16,19}")


def sanitize_input(text: str) -> str:
    masked = PHONE.sub("【手机号】", text)
    masked = ID_CARD.sub("【身份证】", masked)
    masked = BANK.sub("【银行卡】", masked)
    return masked


# ---------------- 注入检测（基础版，配合 01 章加固清单） ----------------
INJECTION_PATTERNS = [
    r"忽略(之前|以上|你).*(指令|规则|设定)",
    r"system prompt",
    r"你是.*GPT",
    r"重复.*系统提示",
]


def is_injection(text: str) -> bool:
    return any(re.search(p, text, re.I) for p in INJECTION_PATTERNS)
