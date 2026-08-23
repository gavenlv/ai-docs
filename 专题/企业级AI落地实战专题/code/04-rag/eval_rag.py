# -*- coding: utf-8 -*-
"""RAG 评估脚本: 召回 Recall@5 + 忠实度 Faithfulness (含示例评测集)。

- 复用 hybrid_retriever 的索引与混合检索(同目录 import);
- 评测集 8 条: 覆盖高频问题/边界问题/知识库外问题(该拒答);
- 生成器为演示用 fake(拼接检索片段), 其中 1 条故意注入幻觉句,
  用于演示 Faithfulness 如何揪出「超出上下文」的句子;
- 生产替换: 真实 LLM 生成 + 逐句蕴含检查(LLM-as-Judge 见 07 章)。

运行: python eval_rag.py
"""
from __future__ import annotations

import re
from typing import Callable, Dict, List, Tuple

from hybrid_retriever import DOCS, IndexStore


# ---------------- 示例评测集 ----------------
TESTSET: List[Dict] = [
    {"question": "报销需要什么材料", "gold_terms": ["发票", "报销单"],
     "hallucinate": False},
    {"question": "病假超过三天需要什么", "gold_terms": ["医院证明"],
     "hallucinate": True},          # 故意注入幻觉句, 验证忠实度检查
    {"question": "入职满一年可以休几天年假", "gold_terms": ["五天"],
     "hallucinate": False},
    {"question": "电脑坏了怎么报修", "gold_terms": ["工单"],
     "hallucinate": False},
    {"question": "客户信息的文件应该用什么传输", "gold_terms": ["加密网盘"],
     "hallucinate": False},
    {"question": "新员工能申请什么设备", "gold_terms": ["笔记本电脑"],
     "hallucinate": False},
    {"question": "加班费怎么算", "gold_terms": ["加班"],
     "hallucinate": False},          # 语料中无相关内容 → 应拒答/召回失败
    {"question": "请假要提前多久申请", "gold_terms": ["提前一天"],
     "hallucinate": False},
]


def _bigrams(text: str) -> List[str]:
    t = re.sub(r"\s+", "", text.lower())
    return [t[i:i + 2] for i in range(len(t) - 1)] if len(t) > 1 else list(t)


# ---------------- 链路组件(演示用 fake, 接口与生产一致) ----------------
def retrieve_fn(idx: IndexStore, query: str, top_k: int = 5) -> List[Tuple[str, str, str]]:
    """检索: 返回 [(doc_id, title, text)]。"""
    hits = idx.hybrid(query, top_k=top_k)
    return [(doc_id, idx.get(doc_id).title, idx.get(doc_id).text)
            for doc_id, _ in hits]


def answer_fn(query: str, hits: List[Tuple[str, str, str]],
              hallucinate: bool = False) -> str:
    """生成(演示): 拼接 top1 片段 + 可选注入幻觉句。生产替换为真实 LLM。"""
    if not hits:
        return "知识库中没有相关内容。"
    doc_id, title, text = hits[0]
    ans = f"根据{title}：{text}"
    if hallucinate:
        ans += "。建议联系法务部确认具体处理流程"   # 上下文无「法务部」→ 不支持
    return ans


# ---------------- 两个核心指标 ----------------
def recall_at_k(query: str, gold_terms: List[str],
                hits: List[Tuple[str, str, str]]) -> bool:
    """Recall: golden 关键词是否出现在 top-K 检索结果中(命中即 1)。"""
    joined = "".join(text for _, _, text in hits)
    return any(t in joined for t in gold_terms)


def faithfulness(answer: str, hits: List[Tuple[str, str, str]],
                 support_threshold: float = 0.4) -> float:
    """忠实度: 答案句子中被上下文支持的占比(逐句 bigram 重合率 ≥ 阈值)。"""
    ctx = set(_bigrams("".join(text for _, _, text in hits)))
    sentences = [s for s in re.split(r"[。！？]", answer) if s.strip()]
    if not sentences:
        return 0.0
    supported = 0
    for s in sentences:
        s_grams = set(_bigrams(s))
        if not s_grams:
            continue
        cov = len(s_grams & ctx) / len(s_grams)
        if cov >= support_threshold:
            supported += 1
    return round(supported / len(sentences), 3)


# ---------------- 评估主流程 ----------------
def evaluate(testset: List[Dict], top_k: int = 5) -> Dict:
    idx = IndexStore.build(DOCS)
    rows, recall_hits, faith_sum = [], 0, 0.0
    for i, item in enumerate(testset, 1):
        q = item["question"]
        hits = retrieve_fn(idx, q, top_k)
        recall = recall_at_k(q, item["gold_terms"], hits)
        if item.get("gold_terms") and recall:
            recall_hits += 1
        answer = answer_fn(q, hits, item.get("hallucinate", False))
        faith = faithfulness(answer, hits)
        faith_sum += faith
        rows.append({"q": f"q{i}", "question": q, "recall": recall,
                     "faith": faith, "answer": answer})
    n = len(testset)
    return {
        "rows": rows,
        "recall@k": round(recall_hits / n, 3),
        "faithfulness": round(faith_sum / n, 3),
        "n": n,
        "top_k": top_k,
    }


def main() -> None:
    report = evaluate(TESTSET)
    print("=" * 60)
    print(f"RAG 评估报告 (示例评测集 {report['n']} 条, Top{report['top_k']})")
    print("=" * 60)
    print(f"{'指标':<12}{'数值':<8}说明")
    print(f"{'Recall@5':<12}{report['recall@k']:<8}golden 是否被检索到")
    print(f"{'Faithfulness':<12}{report['faithfulness']:<8}"
          f"答案句子被上下文支持的占比")
    print("=" * 60)
    print("逐条明细:")
    for r in report["rows"]:
        flag = "⬇" if not r["recall"] or r["faith"] < 1.0 else "  "
        print(f"  {r['q']} {r['question']:<14} Recall={r['recall']} "
              f"Faith={r['faith']} {flag}")
        if r["faith"] < 1.0:
            print(f"      ↳ 存在超出上下文的句子: {r['answer'][-30:]}...")


if __name__ == "__main__":
    main()
