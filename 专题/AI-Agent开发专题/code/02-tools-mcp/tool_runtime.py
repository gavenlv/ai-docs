# 专题/AI-Agent开发专题/code/02-tools-mcp/tool_runtime.py
"""Tool Runtime：超时 / 异常 / 重试 / 并发执行 / 白名单 / 审计日志。

用法：
    python tool_runtime.py
（无需 API Key：演示并发执行、白名单拦截与审计日志）
"""
import concurrent.futures
import time
from datetime import datetime
from typing import Any, Dict, List, Optional

from tools import registry


class ToolRuntime:
    """工具执行环境：为每个工具调用加上白名单、超时、重试与审计。"""

    def __init__(self, timeout: float = 10.0, max_retries: int = 2,
                 max_workers: int = 4, whitelist: Optional[List[str]] = None) -> None:
        self.timeout = timeout
        self.max_retries = max_retries
        self.max_workers = max_workers
        self.whitelist = set(whitelist) if whitelist is not None else None
        self.audit_log: List[Dict[str, Any]] = []  # 审计日志（3.5 工具安全落地）

    def _check_whitelist(self, name: str) -> None:
        if self.whitelist is not None and name not in self.whitelist:
            raise PermissionError(f"工具 {name} 不在白名单内，已拒绝执行")

    def _log(self, name: str, ok: bool, detail: str, duration: float) -> None:
        self.audit_log.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "tool": name,
            "ok": ok,
            "detail": detail,
            "duration_s": round(duration, 3),
        })

    def run(self, name: str, arguments: Optional[Dict[str, Any]] = None) -> Any:
        """执行单个工具：白名单 + 退避重试 + 超时保护，并记录审计日志。"""
        arguments = arguments or {}
        self._check_whitelist(name)
        tool = registry.get(name)
        start = time.time()
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            try:
                with concurrent.futures.ThreadPoolExecutor(max_workers=1) as ex:
                    fut = ex.submit(tool.func, **arguments)
                    result = fut.result(timeout=self.timeout)
                self._log(name, True, "ok", time.time() - start)
                return result
            except concurrent.futures.TimeoutError:
                last_err = TimeoutError(f"工具 {name} 执行超过 {self.timeout}s")
                break  # 超时重试通常无意义，直接失败
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    time.sleep(0.5 * (attempt + 1))  # 退避重试
        self._log(name, False, repr(last_err), time.time() - start)
        raise last_err  # type: ignore[misc]

    def run_many(self, calls: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
        """并发执行多个工具调用（tool_loop 回填前可用它批量执行）。"""
        results: Dict[str, Dict[str, Any]] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            future_map = {
                ex.submit(self.run, c["name"], c.get("arguments", {})): c["name"]
                for c in calls
            }
            for fut in concurrent.futures.as_completed(future_map):
                name = future_map[fut]
                try:
                    results[name] = {"ok": True, "result": fut.result()}
                except Exception as e:
                    results[name] = {"ok": False, "error": f"{type(e).__name__}: {e}"}
        return results


if __name__ == "__main__":
    rt = ToolRuntime(timeout=5, whitelist=["get_current_time", "calculate", "get_weather"])

    print("== 1) 并发执行 3 个工具 ==")
    calls = [
        {"name": "get_weather", "arguments": {"city": "北京", "unit": "celsius"}},
        {"name": "get_current_time", "arguments": {"timezone": "Asia/Shanghai"}},
        {"name": "calculate", "arguments": {"expression": "(3+5)*2"}},
    ]
    for name, r in rt.run_many(calls).items():
        print(f"  {name}: {r}")

    print("\n== 2) 白名单拦截 ==")
    try:
        rt2 = ToolRuntime(whitelist=["get_current_time"])
        rt2.run("calculate", {"expression": "1+1"})
    except PermissionError as e:
        print("  ", e)

    print("\n== 3) 异常处理（非法表达式） ==")
    try:
        rt.run("calculate", {"expression": "hello"})
    except ValueError as e:
        print("  ", e)

    print("\n== 4) 审计日志（只列最近 3 条） ==")
    for entry in rt.audit_log[-3:]:
        print("  ", entry)
