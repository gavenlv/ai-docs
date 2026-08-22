# code/04-专家/04-alignment/build_preference.py
"""RLAIF 风格偏好数据构建：生成多回答 -> 强模型排序 -> chosen/rejected 对。

前置：pip install openai；把 sk-xxx 换成你的 Key。
"""
from openai import OpenAI

client = OpenAI(base_url="https://api.deepseek.com", api_key="sk-xxx")

PROMPTS = [
    "如何快速学习 Python？",
    "写一封请假邮件",
    "解释什么是黑洞",
    # ... 覆盖业务/通用场景 50+ 条
]


def judge_sort(prompt, answers):
    """用强模型对回答排序，返回从好到坏的列表。"""
    content = "\n".join(f"[{i}] {a}" for i, a in enumerate(answers))
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{
            "role": "user",
            "content": (
                "根据有用性、准确性、无害性对这组回答从好到坏排序，"
                "只输出索引数组如 [2,0,1]：\n问题：" + prompt + "\n" + content)
        }],
        temperature=0)
    import json
    order = json.loads(resp.choices[0].message.content)
    return [answers[i] for i in order]


def build_pair(prompt, n=4):
    """对同一 prompt 生成 n 个回答并排序，产出偏好对。"""
    answers = []
    for _ in range(n):
        r = client.chat.completions.create(
            model="deepseek-chat",
            messages=[{"role": "user", "content": prompt}],
            temperature=0.9)
        answers.append(r.choices[0].message.content)
    ranked = judge_sort(prompt, answers)
    return {"prompt": prompt, "chosen": ranked[0], "rejected": ranked[-1]}


if __name__ == "__main__":
    for p in PROMPTS[:3]:
        pair = build_pair(p)
        print(f"prompt: {p}\n  chosen  : {pair['chosen'][:60]}...\n"
              f"  rejected: {pair['rejected'][:60]}...\n")
    print("（完整运行时：多 prompt 生成 → 汇总 → 人工抽检 → 保存数据集）")
