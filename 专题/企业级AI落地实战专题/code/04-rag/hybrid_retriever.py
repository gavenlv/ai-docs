# -*- coding: utf-8 -*-
"""混合检索: BM25(关键词) + 向量(字符 n-gram 语义) + RRF 融合。

纯标准库实现, 用于演示「召回要宽」:
- 中文无分词器时用「字符 bigram」做词项(工程近似, 够演示);
- BM25: tf × idf 加权;
- 向量: bigram 特征计数 → 余弦相似度(假向量, 语义靠字符共现近似);
- RRF 融合: 1/(k+rank) 求和, 与两路分数尺度无关, 稳;
- 元数据过滤: 支持权限(perm)过滤, 演示检索层权限控制。

运行: python hybrid_retriever.py
"""
from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Tuple

# ---------------- 内置示例语料(供演示; 生产改为从索引库加载) ----------------
@dataclass
class Doc:
    doc_id: str
    title: str
    perm: str
    text: str


DOCS: List[Doc] = [
    Doc("d001", "财务报销制度", "finance",
        "员工报销需提交发票与报销单，注明事由、金额与日期。"
        "差旅费报销需附行程单与住宿发票，交通费凭票实报实销。"),
    Doc("d002", "请假制度", "hr",
        "员工请假需提前一天在 OA 提交申请，病假超三天需提供医院证明。"
        "年假按入职年限计算，入职满一年享五天年假。"),
    Doc("d003", "信息安全规范", "it",
        "员工电脑须安装公司统一终端防护软件，禁止私自卸载。"
        "重要文件传输须使用公司加密网盘，禁止用个人网盘传含客户信息的文件。"),
    Doc("d004", "IT 设备申请", "it",
        "新员工入职可在 OA 申请笔记本电脑，标配为 16G 内存开发机。"
        "设备维修走 IT 工单，硬盘故障数据不保证恢复。"),
]


def _bigrams(text: str) -> List[str]:
    """中文按字符 bigram 切词(工程近似): "报销单" → ['报销','销单']。"""
    t = re.sub(r"\s+", "", text.lower())
    return [t[i:i + 2] for i in range(len(t) - 1)] if len(t) > 1 else list(t)


def _tf_idf(term: str, doc_tf: Counter, doc_len: int, n_docs: int,
            df: Counter, avg_len: float) -> float:
    tf = doc_tf[term] / max(doc_len, 1)
    idf = math.log((n_docs + 1) / (df[term] + 0.5) + 1)   # 平滑 BM25 风格 idf
    return tf * idf


@dataclass
class IndexStore:
    docs: List[Doc] = field(default_factory=list)
    _doc_tf: Dict[str, Counter] = field(default_factory=dict)
    _doc_len: Dict[str, int] = field(default_factory=dict)
    _df: Counter = field(default_factory=Counter)
    _vecs: Dict[str, Counter] = field(default_factory=dict)
    _avg_len: float = 0.0

    @classmethod
    def build(cls, docs: Iterable[Doc]) -> "IndexStore":
        idx = cls(docs=list(docs))
        n = len(idx.docs)
        for d in idx.docs:
            grams = _bigrams(d.text)
            tf = Counter(grams)
            idx._doc_tf[d.doc_id] = tf
            idx._doc_len[d.doc_id] = len(grams)
            idx._vecs[d.doc_id] = tf
            for g in set(grams):
                idx._df[g] += 1
        idx._avg_len = sum(idx._doc_len.values()) / max(n, 1)
        return idx

    # ---- 权限过滤条件 ----
    @staticmethod
    def _perm_ok(doc: Doc, perms: Optional[set]) -> bool:
        return perms is None or doc.perm in perms

    # ---- 两路检索 ----
    def bm25(self, query: str, top_k: int = 5,
             perms: Optional[set] = None) -> List[Tuple[str, float]]:
        q_grams = _bigrams(query)
        scores: Dict[str, float] = {}
        for d in self.docs:
            if not self._perm_ok(d, perms):
                continue
            s = sum(_tf_idf(g, self._doc_tf[d.doc_id], self._doc_len[d.doc_id],
                            len(self.docs), self._df, self._avg_len)
                    for g in set(q_grams) & set(self._doc_tf[d.doc_id]))
            if s > 0:
                scores[d.doc_id] = s
        return sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]

    def vector(self, query: str, top_k: int = 5,
               perms: Optional[set] = None) -> List[Tuple[str, float]]:
        q = Counter(_bigrams(query))
        scores: Dict[str, float] = {}
        for d in self.docs:
            if not self._perm_ok(d, perms):
                continue
            v = self._vecs[d.doc_id]
            inter = sum(min(q[g], v[g]) for g in q)          # 近似余弦分子
            norm = math.sqrt(sum(v.values()) ** 2) or 1.0
            scores[d.doc_id] = inter / norm
        return sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]

    # ---- RRF 融合 ----
    def hybrid(self, query: str, top_k: int = 5, rrf_k: int = 60,
               perms: Optional[set] = None) -> List[Tuple[str, float]]:
        bm = [doc_id for doc_id, _ in self.bm25(query, 50, perms)]
        vec = [doc_id for doc_id, _ in self.vector(query, 50, perms)]
        fused: Dict[str, float] = {}
        for rank, doc_id in enumerate(bm + vec):              # RRF: 排名倒数求和
            fused[doc_id] = fused.get(doc_id, 0.0) + 1.0 / (rrf_k + rank + 1)
        return sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]

    def get(self, doc_id: str) -> Doc:
        return next(d for d in self.docs if d.doc_id == doc_id)


def demo() -> None:
    print("=" * 60)
    print("混合检索演示: BM25 + 向量 + RRF 融合 (查询: 报销需要什么材料)")
    print("=" * 60)
    idx = IndexStore.build(DOCS)
    q = "报销需要什么材料"

    print("\n纯 BM25 Top3:")
    for doc_id, s in idx.bm25(q, 3):
        print(f"  {doc_id} {idx.get(doc_id).title}  分数 {s:.3f}")

    print("\n纯向量 Top3:")
    for doc_id, s in idx.vector(q, 3):
        print(f"  {doc_id} {idx.get(doc_id).title}  分数 {s:.3f}")

    print("\nRRF 融合 Top3:")
    for doc_id, s in idx.hybrid(q, 3):
        print(f"  {doc_id} {idx.get(doc_id).title}  融合分 {s:.3f}")

    print("\n权限过滤演示 (用户仅可访问 hr/it, 禁止 finance):")
    for doc_id, s in idx.hybrid(q, 3, perms={"hr", "it"}):
        print(f"  {doc_id} {idx.get(doc_id).title}  perm={idx.get(doc_id).perm}")


if __name__ == "__main__":
    demo()
