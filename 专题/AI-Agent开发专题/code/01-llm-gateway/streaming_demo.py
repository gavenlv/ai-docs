# 专题/AI-Agent开发专题/code/01-llm-gateway/streaming_demo.py
"""FastAPI 流式输出（SSE）：服务端 + 客户端消费示例。

运行：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    uvicorn streaming_demo:app --port 8000

另开终端验证：
    python -c "from streaming_demo import consume; consume()"
"""
import os

import requests
from fastapi import FastAPI
from fastapi.responses import StreamingResponse
from openai import OpenAI

app = FastAPI()
client = OpenAI(
    api_key=os.environ.get("DEEPSEEK_API_KEY"),
    base_url="https://api.deepseek.com",
)


@app.post("/chat/stream")
def chat_stream(body: dict):
    """SSE 流式接口：逐块推送 data: xxx\\n\\n。"""
    messages = body["messages"]

    def gen():
        stream = client.chat.completions.create(
            model="deepseek-chat", messages=messages, stream=True
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                yield f"data: {delta}\n\n"  # SSE 格式
        yield "data: [DONE]\n\n"

    return StreamingResponse(gen(), media_type="text/event-stream")


def consume():
    """客户端逐块消费 SSE 流，实现打字机效果。"""
    resp = requests.post(
        "http://localhost:8000/chat/stream",
        json={"messages": [{"role": "user", "content": "讲个程序员冷笑话"}]},
        stream=True,
    )
    for line in resp.iter_lines():
        if line.startswith(b"data: ") and line != b"data: [DONE]":
            print(line[6:].decode("utf-8", errors="ignore"), end="", flush=True)
    print()
