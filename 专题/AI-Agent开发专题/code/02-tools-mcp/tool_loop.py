# 专题/AI-Agent开发专题/code/02-tools-mcp/tool_loop.py
"""Function Calling 主循环：模型选工具 -> 执行 -> 结果回填 -> 继续，带最大轮次保护。

模型调用思路复用第 01 章 llm_client.py（OpenAI 兼容 SDK + DeepSeek），
这里扩展支持 tools / tool_choice 参数与 tool_calls 结果解析。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python tool_loop.py "北京今天天气怎么样？用摄氏度报告。"
"""
import json
import os
import sys

from openai import OpenAI

from tools import registry

SYSTEM_PROMPT = (
    "你是一个能调用工具的助手。需要实时信息（天气、时间、计算）时，"
    "先调用对应工具，再基于工具结果回答；不要编造数据。"
)


def run_agent(user_input: str, max_rounds: int = 5, model: str = "deepseek-chat",
              base_url: str = "https://api.deepseek.com") -> str:
    """执行一轮完整的 Function Calling 主循环，返回最终回答。

    流程：模型返回工具调用意图 -> 逐个执行工具 -> 结果回填 -> 模型继续，
    直到模型不再请求工具（直接回答）或达到 max_rounds 保护上限。
    """
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url=base_url)
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_input},
    ]
    tools = registry.list_schemas()

    for round_idx in range(1, max_rounds + 1):
        resp = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",     # 自动：模型按需决定是否调用工具
            temperature=0.3,
        )
        msg = resp.choices[0].message
        if not msg.tool_calls:      # 模型没有工具调用意图 -> 直接给出最终回答
            return msg.content or ""

        # 回填助手消息（必须带上 tool_calls，否则后续轮次会报错）
        messages.append({
            "role": "assistant",
            "content": msg.content or "",
            "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
        })
        # 逐个执行工具，并把结果回填为 role="tool" 消息
        for tc in msg.tool_calls:
            name = tc.function.name
            try:
                args = json.loads(tc.function.arguments or "{}")
                result_text = str(registry.get(name).func(**args))
            except Exception as e:  # 执行失败也要回填，让模型知道并自愈
                result_text = f"工具执行失败: {type(e).__name__}: {e}"
            print(f"[round {round_idx}] 调用工具 {name}({args}) -> {result_text[:80]}")
            messages.append({
                "role": "tool",
                "tool_call_id": tc.id,
                "content": result_text,
            })

    # 最大轮次保护：防止模型陷入"无限循环调工具"
    return ("已达到最大工具轮次，停止继续调用工具。"
            "请基于已有信息给出最终回答：" + (messages[-1].get("content") or ""))


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "北京今天天气怎么样？用摄氏度报告。"
    print("=" * 60)
    print("问题:", question)
    print("=" * 60)
    print(run_agent(question))
