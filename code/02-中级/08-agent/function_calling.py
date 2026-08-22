"""02-中级 · 第 8 章配套代码：Function Calling（工具调用）
运行：pip install openai；DEEPSEEK_API_KEY 换成你的 key
"""
import json
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY", "sk-xxx"),
)

# 1. 工具 schema（模型据此知道有什么工具、参数是什么）
tools = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "查询指定城市的当前天气",
            "parameters": {
                "type": "object",
                "properties": {
                    "city": {"type": "string", "description": "城市名"}
                },
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_stock_price",
            "description": "查询指定股票代码的当前价格",
            "parameters": {
                "type": "object",
                "properties": {
                    "symbol": {"type": "string", "description": "股票代码，如 600519"}
                },
                "required": ["symbol"],
            },
        },
    },
]

# 2. 真实工具实现（此处用假数据，实际应调 API）
def get_weather(city: str) -> str:
    return f"{city}：晴，25℃，适宜出行"

def get_stock_price(symbol: str) -> str:
    return f"股票 {symbol} 当前价 151.20 元，涨 1.2%"

TOOL_IMPL = {"get_weather": get_weather, "get_stock_price": get_stock_price}


def run_conversation(user_input: str):
    messages = [{"role": "user", "content": user_input}]

    # 第一轮：模型决定是否调用工具
    resp = client.chat.completions.create(
        model="deepseek-chat", messages=messages, tools=tools)

    # 循环执行工具调用
    while resp.choices[0].message.tool_calls:
        tool_call = resp.choices[0].message.tool_calls[0]
        name = tool_call.function.name
        args = json.loads(tool_call.function.arguments)
        result = TOOL_IMPL[name](**args)
        print(f"[调用工具] {name}{args} → {result}")

        messages.append(resp.choices[0].message)
        messages.append({
            "role": "tool",
            "tool_call_id": tool_call.id,
            "content": result,
        })
        resp = client.chat.completions.create(
            model="deepseek-chat", messages=messages, tools=tools)

    return resp.choices[0].message.content


if __name__ == "__main__":
    for q in ["上海天气怎么样？", "帮我查一下茅台股票价格", "今天天气和茅台股价都告诉我"]:
        print(f"\n用户：{q}")
        print("助手：", run_conversation(q))
