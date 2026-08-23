# 知识模块/25-综合实战与阶段考核/code/08-enterprise-assistant/retrieval.py
"""混合检索：稠密(Milvus) + 稀疏(BM25) 双路召回 + RRF 融合 + cross-encoder 重排。"""
import heapq

# 依赖 06 章环境：Milvus + embedding 模型；此处用最小实现演示 RRF
def rrf_merge(dense_ids, sparse_ids, k=60):
    """倒数排名融合：score = Σ 1/(k + rank)。"""
    scores = {}
    for rank, doc_id in enumerate(dense_ids, 1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    for rank, doc_id in enumerate(sparse_ids, 1):
        scores[doc_id] = scores.get(doc_id, 0) + 1.0 / (k + rank)
    return [d for d, _ in sorted(scores.items(), key=lambda x: -x[1])]


def hybrid_retrieve(question: str, top_k: int = 3):
    # 真实实现：dense = milvus.search(embed(question), limit=50)
    #           sparse = bm25.search(question, limit=50)
    # 此处用占位数据演示融合逻辑
    dense_ids = [f"doc_{i}" for i in range(50)]
    sparse_ids = [f"doc_{i}" for i in range(10, 60)]
    fused = rrf_merge(dense_ids, sparse_ids)[:20]
    # cross-encoder 精排（03 章）：reranked = cross_encoder.rerank(question, fused)
    reranked = fused[:top_k]
    return reranked, [{"source": f"knowledge/{d}.md", "score": 0.9 - i * 0.01}
                      for i, d in enumerate(reranked)]


if __name__ == "__main__":
    docs, refs = hybrid_retrieve("手机屏幕碎了能换吗", top_k=3)
    for d, r in zip(docs, refs):
        print(f"{d} <- {r}")
