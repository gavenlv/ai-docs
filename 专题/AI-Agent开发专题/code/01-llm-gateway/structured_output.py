# 专题/AI-Agent开发专题/code/01-llm-gateway/structured_output.py
"""结构化输出：JSON Mode + Pydantic 校验 + 错误反喂重试。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python structured_output.py
"""
import json
from typing import List, Literal

from pydantic import BaseModel, ValidationError

from llm_client import LLMClient


class SentimentResult(BaseModel):
    """评论情感分析结果（演示 Schema）。"""

    sentiment: Literal["positive", "negative", "neutral"]
    score: int  # 1~5
    keywords: List[str]
    summary: str


def extract_with_retry(llm, text, max_retries=3) -> SentimentResult:
    """抽取评论信息，失败时把校验错误反喂给模型重试。

    链路：json.loads 保证"是 JSON" → Pydantic 保证"字段对" → 失败反喂重试。
    """
    schema_hint = '{"sentiment": "positive|negative|neutral", "score": 1-5, '
    schema_hint += '"keywords": ["..."], "summary": "一句话"}'
    prompt = f"""从以下评论提取信息，只输出 JSON，不要任何解释。
要求的 JSON 结构：{schema_hint}

评论：{text}"""

    for attempt in range(max_retries):
        content = llm.chat(
            [{"role": "user", "content": prompt}],
            temperature=0,
            response_format={"type": "json_object"},
        )
        try:
            data = json.loads(content)          # 1. 先保证是合法 JSON
            return SentimentResult(**data)      # 2. Pydantic 校验字段
        except (json.JSONDecodeError, ValidationError) as e:
            if attempt == max_retries - 1:
                raise RuntimeError(f"重试 {max_retries} 次仍无法解析: {e}") from e
            print(f"[校验失败 {attempt + 1}] 反喂错误给模型重试: {e}")
            # 3. 纠错：把错误信息反喂给模型，让它自修正
            prompt += f"\n\n上次输出解析失败，错误：{e}\n请重新输出符合要求的 JSON。"
    raise RuntimeError("unreachable")


if __name__ == "__main__":
    llm = LLMClient("deepseek")
    r = extract_with_retry(llm, "这家店的牛肉面真好吃，就是上菜有点慢。")
    print(r)
    print(r.keywords)
