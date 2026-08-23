# 专题/AI-Agent开发专题/code/05-multi-agent/debate_agents.py
"""辩论/评审模式：多视角评审同一答案，取综合结论。

两个评审 Agent 分别以不同视角（严格性 / 完整性）评审同一份答案，
再由仲裁 Agent（Adjudicator）综合双方意见给出最终结论——降低单点偏差。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python debate_agents.py
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

# 复用第 01 章统一模型调用封装
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))
from llm_client import LLMClient  # noqa: E402


class CriticAgent:
    """带固定评审视角的评审 Agent。"""

    def __init__(self, name: str, perspective: str, llm: LLMClient):
        self.name = name
        self.perspective = perspective
        self.llm = llm

    def review(self, question: str, answer: str) -> Dict:
        prompt = (
            f"你是评审专家「{self.name}」。你的评审视角：{self.perspective}\n"
            "请评审下面这份答案，只输出 JSON："
            '{"score": 1-5, "issues": ["问题1", "问题2"], '
            '"suggestions": "改进建议"}\n'
            f"问题：{question}\n答案：{answer}"
        )
        for attempt in range(3):
            content = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            try:
                data = json.loads(content)
                return {"reviewer": self.name, **data}
            except json.JSONDecodeError as e:
                print(f"[{self.name} 重试 {attempt + 1}] {e}")
        return {"reviewer": self.name, "score": 0,
                "issues": ["评审输出解析失败"], "suggestions": ""}


class Adjudicator:
    """仲裁 Agent：综合多位评审意见，给出最终结论。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def adjudicate(self, question: str, answer: str,
                   reviews: List[Dict]) -> Dict:
        review_text = "\n".join(
            f"【{r['reviewer']}】评分 {r['score']}，"
            f"问题：{'；'.join(r['issues'])}，建议：{r['suggestions']}"
            for r in reviews
        )
        prompt = (
            "你是评审委员会主席。基于以下多位评审的意见，对这份答案给出最终结论："
            '只输出 JSON：{"final_score": 1-5, "verdict": "通过|不通过", '
            '"comments": "综合修改建议"}\n'
            f"问题：{question}\n答案：{answer}\n\n评审意见：\n{review_text}"
        )
        for attempt in range(3):
            content = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            try:
                data = json.loads(content)
                return data
            except json.JSONDecodeError as e:
                print(f"[仲裁重试 {attempt + 1}] {e}")
        return {"final_score": 0, "verdict": "不通过", "comments": "仲裁输出解析失败"}


def main():
    llm = LLMClient("deepseek")   # 需要 DEEPSEEK_API_KEY
    question = "如何降低多 Agent 系统的 Token 成本？"
    answer = llm.chat(
        [{"role": "user", "content": question}],
        temperature=0.3, max_tokens=512,
    )
    print(f"问题：{question}\n\n待评审答案：{answer}\n")

    critics = [
        CriticAgent("严格派", "侧重正确性与事实准确性，警惕夸大或错误表述", llm),
        CriticAgent("完整派", "侧重覆盖度与可操作性，找出遗漏的重要方案", llm),
    ]
    reviews = [c.review(question, answer) for c in critics]
    for r in reviews:
        print(f"[{r['reviewer']}] 评分 {r['score']}，"
              f"问题：{'；'.join(r['issues'])}")

    final = Adjudicator(llm).adjudicate(question, answer, reviews)
    print(f"\n=== 仲裁结论 ===\n总分 {final['final_score']}，"
          f"{final['verdict']}\n{final['comments']}")


if __name__ == "__main__":
    main()