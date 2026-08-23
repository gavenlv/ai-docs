# 知识模块/11-大模型与提示工程/code/01-prompt-advanced/cot_experiment.py
"""数学推理 CoT 对比实验：Zero-shot vs CoT vs Self-Consistency。

预期（DeepSeek 类模型）：Zero-shot ~50%，CoT ~80%，Self-Consistency ~90%。
使用前：pip install openai；把 sk-xxx 换成你的 Key。
"""
import json
import random
import re
from collections import Counter

from openai import OpenAI

client = OpenAI(api_key="sk-xxx", base_url="https://api.deepseek.com")

# 测试集：10 道小学数学题（人工标注答案）
PROBLEMS = [
    ("小明有 12 个苹果，给了小红 5 个，又买了 3 个，现在几个？", 10),
    ("一本书 240 页，每天读 30 页，读 6 天后还剩几页？", 60),
    ("一支笔 3 元，买 4 支笔和 2 个本子（每本 2 元），一共多少钱？", 16),
    ("商店有 50 个面包，上午卖出 18 个，下午卖出 14 个，还剩几个？", 18),
    ("一辆车每小时行驶 60 公里，行驶 3.5 小时后走了多少公里？", 210),
    ("妈妈买了 3 千克苹果，每千克 8 元，付了 50 元，应找回多少？", 26),
    ("一个数的 3 倍是 27，这个数加 5 等于多少？", 14),
    ("操场有 4 排树，每排 12 棵，其中松树 20 棵，其余是杨树，杨树几棵？", 28),
    ("甲乙两地相距 120 千米，客车 2 小时到达，平均每小时行多少千米？", 60),
    ("小华有 30 元，买练习本花去 8 元，买笔花去 6 元，还剩多少元？", 16),
]


def ask(prompt, temperature=0.0):
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=temperature)
    return resp.choices[0].message.content


def zero_shot(q):
    return ask(f"问题：{q}\n答案：")


def cot(q):
    return ask(f"问题：{q}\n请分步推理，最后给出答案。")


def self_consistency(q):
    answers = []
    for _ in range(5):  # 采样 5 条路径
        r = ask(f"问题：{q}\n请分步推理，最后给出答案。", temperature=0.7)
        m = re.search(r"答案[:：]?\s*(\d+)", r)
        if m:
            answers.append(int(m.group(1)))
    return max(answers, key=answers.count) if answers else None


def extract_answer(text):
    # 取最后一行里的数字
    m = re.search(r"(\d+)", text.split("\n")[-1])
    return int(m.group(1)) if m else None


def eval_acc(method):
    correct = 0
    for q, ans in PROBLEMS:
        r = method(q)
        pred = extract_answer(r) if isinstance(r, str) else r
        if pred == ans:
            correct += 1
    return correct / len(PROBLEMS)


if __name__ == "__main__":
    print(f"Zero-shot:         {eval_acc(zero_shot):.0%}")
    print(f"CoT:               {eval_acc(cot):.0%}")
    print(f"Self-Consistency:  {eval_acc(self_consistency):.0%}")
