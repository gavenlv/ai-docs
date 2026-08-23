# 知识模块/17-LLMOps与AI工程化/code/judge_eval.py
"""LLM-as-a-Judge：对黄金集批量打分并输出回归报告。

使用前：pip install openai
把 YOUR_KEY 换成你的 DeepSeek/OpenAI API Key。
"""
import json
from openai import OpenAI

client = OpenAI(base_url="https://api.deepseek.com", api_key="YOUR_KEY")

RUBRIC = """你是一位严格的评估员。请根据以下标准给回答打分（1~5分）：
5分：准确、完整、忠实于参考事实，无幻觉；
4分：基本正确，略有遗漏；
3分：部分正确但有明显错误或幻觉；
2分：大部分错误；
1分：完全无关或有害。
只输出一个数字，不要解释。"""

GOLDEN_SET = [
    {
        "question": "RAG 中 cross-encoder 和 bi-encoder 的区别？",
        "reference": "bi-encoder 将查询与文档分别编码为向量后点积，可预计算索引，快但精度低；"
                     "cross-encoder 将查询与文档拼接后一起编码，精度高但无法预计算，速度慢，通常用于重排。",
    },
    # 真实项目请从线上日志抽样 100~1000 条人工标注
]


def judge(question: str, answer: str, reference: str) -> int:
    prompt = f"""【问题】{question}
【模型回答】{answer}
【参考答案】{reference}
{RUBRIC}"""
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[{"role": "user", "content": prompt}],
        temperature=0,
    )
    return int(resp.choices[0].message.content.strip())


def run_regression(model_answer_fn, threshold=4.0):
    scores = []
    for case in GOLDEN_SET:
        answer = model_answer_fn(case["question"])
        score = judge(case["question"], answer, case["reference"])
        scores.append(score)
        print(f"[{score}/5] Q: {case['question'][:20]}...")
    avg = sum(scores) / len(scores)
    passed = avg >= threshold
    print(f"\n平均分: {avg:.2f}  |  阈值: {threshold}  |  结论: "
          f"{'通过' if passed else '未通过, 禁止合并!'}")
    return passed


if __name__ == "__main__":
    # 用最简单的规则回答模拟被测模型（故意答错，演示"回归不通过"）
    run_regression(lambda q: "cross-encoder 更快，bi-encoder 更准。")
