# -*- coding: utf-8 -*-
"""重排器: 对召回候选做精排(Top50 → Top5)。

演示用特征打分(纯标准库, 可运行):
- query 词项覆盖率(query 的字符 bigram 有多少出现在片段里);
- 片段长度适中(过长过短扣分);
- 位置靠前加分(近似「文档开头更可能是总纲」, 工程启发式)。

生产替换: 用 Cross-Encoder(如 bge-reranker)或 LLM 打分, 保持 rerank() 接口不变。
运行: python reranker.py
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import List, Tuple


def _bigrams(text: str) -> List[str]:
    t = re.sub(r"\s+", "", text.lower())
    return [t[i:i + 2] for i in range(len(t) - 1)] if len(t) > 1 else list(t)


@dataclass
class Candidate:
    chunk_id: str
    text: str
    title: str = ""
    pos: int = 0          # 在文档中的相对位置 0~1(越靠前越小)


def rerank(query: str, candidates: List[Candidate], top_k: int = 5,
           ideal_len: int = 150) -> List[Tuple[Candidate, float]]:
    """特征打分排序, 返回 (candidate, score) 按分从高到低。"""
    q_grams = set(_bigrams(query))
    scored = []
    for c in candidates:
        c_grams = set(_bigrams(c.text))
        coverage = len(q_grams & c_grams) / max(len(q_grams), 1)   # 词覆盖率
        length = len(c.text)
        len_penalty = math.exp(-abs(length - ideal_len) / ideal_len)  # 长度适中
        pos_bonus = 1.0 - min(c.pos, 1.0) * 0.5                     # 靠前加分
        score = 0.6 * coverage + 0.25 * len_penalty + 0.15 * pos_bonus
        scored.append((c, round(score, 3)))
    scored.sort(key=lambda kv: -kv[1])
    return scored[:top_k]


def demo() -> None:
    print("=" * 60)
    print("重排演示: 特征精排 (query: 报销需要什么材料)")
    print("=" * 60)
    query = "报销需要什么材料"
    cands = [
        Candidate("c17", "员工报销需提交发票与报销单，注明事由、金额与日期。"
                        "差旅费报销需附行程单与住宿发票。", title="财务报销制度", pos=0.1),
        Candidate("c05", "发票是报销的核心凭证，增值税专用发票与普通发票均可。",
                  title="财务报销制度", pos=0.2),
        Candidate("c21", "差旅费报销需额外附上行程单与住宿发票。",
                  title="员工手册", pos=0.4),
        Candidate("c09", "员工请假需提前一天在 OA 提交申请，病假超三天需证明。",
                  title="请假制度", pos=0.3),
        Candidate("c31", "新员工入职可在 OA 申请笔记本电脑，标配 16G 内存开发机。",
                  title="IT 设备申请", pos=0.6),
        Candidate("c12", "重要文件传输须使用公司加密网盘，禁止用个人网盘传输。",
                  title="信息安全规范", pos=0.5),
    ]
    print("\n原始召回(6 条) → 精排 Top3:")
    for c, s in rerank(query, cands, top_k=3):
        print(f"  {c.chunk_id} [{c.title}] score={s}  {c.text[:24]}...")


if __name__ == "__main__":
    demo()
