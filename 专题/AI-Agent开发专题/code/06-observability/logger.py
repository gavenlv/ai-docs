# 专题/AI-Agent开发专题/code/06-observability/logger.py
"""结构化日志：JSON 行 + 敏感信息脱敏。

为什么用 JSON 行日志：
- 每行一个 JSON 对象，可被 Filebeat / Loki / ELK 直接采集、按字段检索；
- 相比纯文本日志，更易做聚合与告警（如按 trace_id 拉取一次任务的完整日志）。

脱敏规则（教学演示版，生产建议接入 DLP / 更完善的正则库）：
- sk- 开头的 API Key / Bearer 令牌
- api_key / authorization 等键值对中的密钥
- 手机号（11 位，1 开头）
- 邮箱

用法：
    from logger import get_logger
    log = get_logger("gateway")
    log.info("request_done", trace_id="abc", latency_s=0.85)
"""
import json
import re
import sys
import time
from typing import Any, Dict, Optional

# 敏感模式（先处理长模式，避免部分脱敏残留）
_REDACT_PATTERNS = [
    (re.compile(r"(?i)\b(sk-[A-Za-z0-9_-]{6,})\b"), "<API_KEY>"),
    (re.compile(r"(?i)(api[_-]?key\s*[=:]\s*)([^\s,;\"']+)"), r"\1<REDACTED>"),
    (re.compile(r"(?i)(authorization\s*[=:]\s*(?:bearer\s+)?)([^\s,;\"']+)"),
     r"\1<REDACTED>"),
    (re.compile(r"1[3-9]\d{9}"), "<PHONE>"),
    (re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+"), "<EMAIL>"),
]


def redact(text: str) -> str:
    """对单个字符串脱敏，返回可安全落日志的版本。"""
    if not isinstance(text, str):
        return text
    for pattern, repl in _REDACT_PATTERNS:
        text = pattern.sub(repl, text)
    return text


def _redact_recursive(value: Any) -> Any:
    """递归脱敏：把 dict / list 中所有字符串字段都过一遍脱敏。"""
    if isinstance(value, dict):
        return {k: _redact_recursive(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_redact_recursive(v) for v in value]
    if isinstance(value, str):
        return redact(value)
    return value


class JSONLogger:
    """JSON 行日志器：固定上下文（logger / trace_id 等）自动带上。"""

    LEVELS = {"DEBUG": 10, "INFO": 20, "WARN": 30, "ERROR": 40}

    def __init__(self, level: str = "INFO", context: Optional[Dict[str, Any]] = None):
        self.level = self.LEVELS.get(str(level).upper(), 20)
        self.context = dict(context or {})

    def child(self, **context: Any) -> "JSONLogger":
        """返回带追加上下文的子 logger（如绑定 trace_id 后一路带上）。"""
        return JSONLogger(level=self._level_name(), context={**self.context, **context})

    def _level_name(self) -> str:
        for name, val in self.LEVELS.items():
            if val == self.level:
                return name
        return "INFO"

    def log(self, level: str, event: str, **fields: Any) -> None:
        """输出一行 JSON（自动脱敏）。低于当前级别的记录直接丢弃。"""
        if self.LEVELS.get(level, 20) < self.level:
            return
        record = {
            "ts": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "level": level,
            "event": event,
            **self.context,
            **fields,
        }
        safe = _redact_recursive(record)
        print(json.dumps(safe, ensure_ascii=False), file=sys.stdout, flush=True)

    def debug(self, event: str, **fields: Any) -> None:
        self.log("DEBUG", event, **fields)

    def info(self, event: str, **fields: Any) -> None:
        self.log("INFO", event, **fields)

    def warn(self, event: str, **fields: Any) -> None:
        self.log("WARN", event, **fields)

    def error(self, event: str, **fields: Any) -> None:
        self.log("ERROR", event, **fields)


def get_logger(name: str = "app", level: str = "INFO") -> JSONLogger:
    """获取命名 logger。"""
    return JSONLogger(level=level, context={"logger": name})


if __name__ == "__main__":
    log = get_logger("demo")
    log.info("boot", version="0.1.0")
    # 以下字段会自动脱敏（邮箱 / Key / 内嵌密钥）
    log.info("chat",
             user="alice@example.com",
             request_content="帮我查一下余额",
             response_snippet="好的，您的余额是 123 元",
             api_key="sk-1234567890abcdef",
             raw_curl='curl -H "Authorization: Bearer sk-abcdef123456"')
    log.warn("rate_limited", client_ip="1.3.5.7")
