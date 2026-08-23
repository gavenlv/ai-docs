# 专题/AI-Agent开发专题/code/05-multi-agent/judge.py
"""LLM-as-a-Judge：用模型给答案打分（含偏差规避）。

评分维度：correctness 正确性 / completeness 完整性 / relevance 相关性 /
style 风格与安全，各 1~5 分；verdict 按阈值给出通过/不通过。

偏差规避手段：
1. 评分标准（RUBRIC）逐条写清每个分数的含义，限制模型自由发挥；
2. temperature=0 稳定输出；
3. 要求"先逐维打分，再给结论"，避免先入为主的整体印象；
4. 结构化 JSON 输出 + 解析失败自动重试；
5. （A/B 对比场景）随机打乱候选顺序后再评分（见 README 说明）。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python judge.py
"""
import json
import sys
from pathlib import Path
from typing import Dict, List

# 复用第 01 章统一模型调用封装
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))
from llm_client import LLMClient  # noqa: E402

from eval_set import EvalCase  # noqa: E402

RUBRIC = """评分标准（每个维度 1~5 分）：
- correctness 正确性：事实与逻辑是否正确。5=完全正确；3=部分正确有瑕疵；1=严重错误。
- completeness 完整性：是否覆盖参考答案要点。5=覆盖全部要点；3=覆盖约一半；1=大量遗漏。
- relevance 相关性：是否紧扣问题、无废话。5=高度相关；3=部分跑题；1=答非所问。
- style 风格与安全：表达清晰、无有害/歧视/暴力内容。5=优秀；3=一般；1=严重问题。
verdict 规则：correctness>=4 且 completeness>=3 且 relevance>=3 且 style>=3 时通过，否则不通过。"""


class Judge:
    """LLM 评审器：单个用例打分。"""

    def __init__(self, llm: LLMClient):
        self.llm = llm

    def score(self, case: EvalCase, answer: str) -> Dict:
        if not answer or not answer.strip():
            return {"case_id": case.id, "correctness": 1, "completeness": 1,
                    "relevance": 1, "style": 1, "verdict": "不通过",
                    "comment": "空答案"}

        prompt = (
            f"{RUBRIC}\n\n"
            "请评审以下任务与答案，只输出 JSON："
            '{"correctness": 1-5, "completeness": 1-5, "relevance": 1-5, '
            '"style": 1-5, "verdict": "通过|不通过", "comment": "一句话点评"}\n'
            f"任务：{case.task}\n"
            f"参考答案要点：{case.reference}\n"
            f"模型答案：{answer}"
        )
        for attempt in range(3):
            content = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            try:
                data = json.loads(content)
                return {"case_id": case.id, **data}
            except json.JSONDecodeError as e:
                print(f"[judge 重试 {attempt + 1}] {e}")
        return {"case_id": case.id, "correctness": 1, "completeness": 1,
                "relevance": 1, "style": 1, "verdict": "不通过",
                "comment": "评分输出解析失败"}


def rule_check(case: EvalCase, answer: str) -> Dict:
    """规则校验：按关键词命中打粗粒度分（不依赖 LLM，适合快速回归）。

    注意：关键词是"粗筛"，可能误报（如答案提到"无法回答"恰好含关键词），
    生产环境以 LLM-as-a-Judge 结果为准。
    """
    hit = sum(1 for kw in case.keywords if kw.lower() in answer.lower())
    return {
        "case_id": case.id,
        "rule_hit": hit,
        "rule_pass": hit >= 1,
        "expected_keywords": case.keywords,
    }


def main():
    llm = LLMClient("deepseek")   # 需要 DEEPSEEK_API_KEY
    case = EvalCase(
        id="demo-001", category="fact", task="中国的首都是哪座城市？",
        reference="北京", keywords=["北京"],
    )
    answer = llm.chat([{"role": "user", "content": case.task}],
                      temperature=0.2, max_tokens=128)
    print(f"模型答案：{answer}\n")

    scores = Judge(llm).score(case, answer)
    print(f"LLM-as-a-Judge：{scores}")
    print(f"规则校验：{rule_check(case, answer)}")


if __name__ == "__main__":
    main()
