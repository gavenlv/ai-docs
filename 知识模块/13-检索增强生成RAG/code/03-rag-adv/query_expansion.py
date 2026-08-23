# 知识模块/13-检索增强生成RAG/code/03-rag-adv/query_expansion.py
"""查询改写：Multi-Query（多角度改写）+ HyDE（假设答案检索）。

使用前：pip install openai；把 sk-xxx 换成你的 Key。
"""
import json

from openai import OpenAI

client = OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com")


def multi_query(question, n=3):
    """把一个问题改写成 n 个不同角度的检索查询。"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "user",
            "content": (f"针对问题生成 {n} 个不同的搜索查询"
                        "（从不同角度、同义词、子问题），"
                        f"只输出 JSON 对象，格式 {{\"queries\": [...]}}：\n{question}")
        }],
        response_format={"type": "json_object"},
        temperature=0.7)
    return json.loads(resp.choices[0].message.content)["queries"]


def hyde(question):
    """假设答案检索：先生成假设答案，用答案去检索（对'查询短、文档长'场景有效）。"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "user",
            "content": f"请先草拟一个答案（假设你知道答案）：\n{question}"
        }])
    return resp.choices[0].message.content


if __name__ == "__main__":
    q = "手机屏幕碎了怎么办"
    print("原始问题:", q)
    print("Multi-Query:", multi_query(q))
    print("HyDE 假设答案:", hyde(q)[:80], "...")
