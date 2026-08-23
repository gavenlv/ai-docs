# code/03-高级/02-finetune-adv/generate_data.py
"""Self-Instruct 风格扩数据：种子数据 → 大模型生成同风格样本 → 去重 → 抽检。

使用前：pip install openai；把 sk-xxx 换成你的 Key。
"""
import json

from openai import OpenAI

client = OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com")

# 20 条人工种子（示例 2 条，生产请人工编写覆盖各场景）
SEEDS = [
    {"instruction": "你是客服。用户说'我想退订会员'",
     "output": "好的，帮您退订。请问是立即生效还是月底生效？"},
    {"instruction": "你是客服。用户说'我流量扣得太快了'",
     "output": "帮您查询流量使用明细，请问需要核对哪个月的账单？"},
]


def generate_from_seed(seed):
    """让模型模仿种子风格生成 3 条新对话（不同场景）。"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "user",
            "content": (
                "模仿以下客服对话的风格和语气，生成 3 条类似的客服对话"
                "（不同场景，如改套餐、查账单、投诉网络），只输出 JSON 数组：\n"
                + json.dumps(seed, ensure_ascii=False))
        }],
        response_format={"type": "json_object"},
        temperature=0.8)
    return json.loads(resp.choices[0].message.content)


def dedup(items, threshold=0.95):
    """用 embedding 相似度去重（示例：用文本包含度近似）。"""
    seen, out = [], []
    for it in items:
        text = it["instruction"]
        if not any(text in s or s in text for s in seen):
            seen.append(text)
            out.append(it)
    return out


if __name__ == "__main__":
    all_items = []
    for seed in SEEDS:
        generated = generate_from_seed(seed)
        # 兼容 {"queries": [...]} / [...] 两种返回
        all_items += generated.get("samples") or generated.get("queries") \
            or generated if isinstance(generated, list) else [generated]

    all_items = dedup(all_items)
    print(f"生成并去重后样本数: {len(all_items)}")
    print("示例:", json.dumps(all_items[0], ensure_ascii=False))
    print("\n下一步: 人工抽检 10% -> 校验 JSON 格式 -> 存成训练集")
