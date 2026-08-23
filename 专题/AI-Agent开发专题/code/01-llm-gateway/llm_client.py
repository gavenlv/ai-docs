# 专题/AI-Agent开发专题/code/01-llm-gateway/llm_client.py
"""LLM 统一调用封装：多厂商 + 超时 + 退避重试 + 流式。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python llm_client.py

    # 切换厂商（需对应环境变量）：
    llm = LLMClient("qwen")      # 需 DASHSCOPE_API_KEY
    llm = LLMClient("openai")    # 需 OPENAI_API_KEY
"""
import os
import time

from openai import OpenAI

PROVIDERS = {
    "deepseek": {
        "base_url": "https://api.deepseek.com",
        "env": "DEEPSEEK_API_KEY",
        "model": "deepseek-chat",
    },
    "qwen": {
        "base_url": "https://dashscope.aliyuncs.com/compatible-mode/v1",
        "env": "DASHSCOPE_API_KEY",
        "model": "qwen-plus",
    },
    "openai": {
        "base_url": "https://api.openai.com/v1",
        "env": "OPENAI_API_KEY",
        "model": "gpt-4o-mini",
    },
}


class LLMClient:
    """统一模型调用：多厂商 + 超时 + 重试。"""

    def __init__(self, provider="deepseek", model=None, timeout=60, max_retries=2):
        cfg = PROVIDERS[provider]
        api_key = os.environ.get(cfg["env"])
        if not api_key:
            raise RuntimeError(f"缺少环境变量 {cfg['env']}")
        self.client = OpenAI(api_key=api_key, base_url=cfg["base_url"], timeout=timeout)
        self.model = model or cfg["model"]
        self.max_retries = max_retries

    def chat(self, messages, temperature=0.3, max_tokens=1024,
             response_format=None, stream=False):
        """单次对话。失败自动退避重试；重试耗尽后抛出异常。

        stream=True 时返回拼接后的完整文本（演示用；生产建议逐块消费）。
        """
        for attempt in range(self.max_retries + 1):
            try:
                resp = self.client.chat.completions.create(
                    model=self.model,
                    messages=messages,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    stream=stream,
                )
                if stream:
                    return "".join(
                        c.choices[0].delta.content or ""
                        for c in resp
                        if c.choices and c.choices[0].delta
                    )
                return resp.choices[0].message.content
            except Exception as e:
                if attempt == self.max_retries:
                    raise
                print(f"[重试 {attempt + 1}/{self.max_retries}] {e}")
                time.sleep(1.5 * (attempt + 1))  # 指数退避


if __name__ == "__main__":
    llm = LLMClient("deepseek")  # 切换 qwen/openai 只改这里
    answer = llm.chat(
        [{"role": "user", "content": "用一句话介绍什么是 Agent"}],
        temperature=0.3,
    )
    print(answer)
