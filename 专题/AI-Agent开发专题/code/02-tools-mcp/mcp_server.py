# 专题/AI-Agent开发专题/code/02-tools-mcp/mcp_server.py
"""MCP Server：用官方 mcp SDK（FastMCP）暴露"当前时间 / 安全计算"两个工具。

运行：
    python mcp_server.py
（默认 stdio 传输；用 mcp_client_demo.py 或任意 MCP Client（Claude Desktop、
Cursor 等）连接调用。本例也可由 tool_loop 之外的 Agent 直接消费，展示
"统一接入协议"如何消除重复对接成本）
"""
import re
from datetime import datetime
from zoneinfo import ZoneInfo

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-tools", instructions="提供当前时间查询与安全数学计算工具。")


@mcp.tool()
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定时区的当前时间。timezone 为 IANA 时区名，如 Asia/Shanghai、UTC。"""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        raise ValueError(f"未知时区: {timezone}")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")


@mcp.tool()
def calculate(expression: str) -> str:
    """安全地计算数学表达式，例如 '(3+5)*2'。只允许数字、四则运算与括号。"""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        raise ValueError("表达式含非法字符，只支持数字、+ - * / 与括号")
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        raise ValueError(f"表达式无法计算: {e}") from e


if __name__ == "__main__":
    mcp.run()  # 默认 stdio 传输
