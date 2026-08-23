# 知识模块/17-LLMOps与AI工程化/code/router.py
"""模型路由：简单任务走小模型，复杂任务走大模型，平均成本降 60%+。

需要：本地用 vLLM 部署一个 7B 小模型（见 07 章），或替换成任意便宜 API。
"""
from openai import OpenAI

small = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY")   # 本地 vLLM 部署的 7B
big = OpenAI(base_url="https://api.deepseek.com", api_key="YOUR_KEY")  # 大模型

# 规则路由：命中简单任务关键词 -> 小模型
SIMPLE_KEYWORDS = ["分类", "翻译", "总结一句话", "提取关键词", "打标签"]


def route(question: str):
    if any(k in question for k in SIMPLE_KEYWORDS):
        return small, "small"
    # 兜底：让大模型判断难度（router-as-a-judge），复杂问题才用大模型
    resp = big.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content":
                   f"这个问题需要多步推理或专业领域知识吗？只回答 需要/不需要。\n问题:{question}"}],
        temperature=0,
    )
    return (big, "big") if resp.choices[0].message.content.startswith("需要") else (small, "small")


def ask(question: str):
    model, tier = route(question)
    resp = model.chat.completions.create(
        model="qwen2.5-7b-instruct" if tier == "small" else "deepseek-chat",
        messages=[{"role": "user", "content": question}],
    )
    print(f"[路由: {tier}] {resp.choices[0].message.content[:50]}")
    return resp


if __name__ == "__main__":
    ask("把这句话分类：'这手机屏幕碎了'（售前/售后/无关）")   # -> small
    ask("推导一下：A 比 B 高，B 比 C 高，谁最高？请逐步思考")   # -> big
