# 专题/AI-Agent开发专题/code/02-tools-mcp/mcp_client_demo.py
"""MCP Client：连接本地 stdio MCP Server，完成"发现工具 -> 调用工具"。

运行：
    python mcp_client_demo.py
（无需 API Key：以子进程方式拉起 mcp_server.py，走 MCP 协议发现并调用工具）
"""
import asyncio

from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

SERVER_CMD = "python"
SERVER_SCRIPT = "mcp_server.py"


async def main() -> None:
    params = StdioServerParameters(command=SERVER_CMD, args=[SERVER_SCRIPT])
    async with stdio_client(params) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # 1) 工具发现：MCP 协议让 Client 免配置拿到 Server 全部能力
            tools = await session.list_tools()
            print("MCP Server 暴露的工具:")
            for t in tools.tools:
                print(f"  - {t.name}: {t.description}")

            # 2) 工具调用：参数按 JSON Schema 传
            r1 = await session.call_tool("get_current_time", {"timezone": "Asia/Shanghai"})
            print("call get_current_time:", r1.content[0].text)
            r2 = await session.call_tool("calculate", {"expression": "(3+5)*2"})
            print("call calculate('(3+5)*2'):", r2.content[0].text)


if __name__ == "__main__":
    asyncio.run(main())
