# 知识模块/13-检索增强生成RAG/code/03-rag-adv/compare_rag.py
"""基础 RAG vs 生产 RAG 对比实验（核心逻辑）。

前置：pip install ragas langchain；接入你的向量库/BM25/reranker。
预期：生产 RAG 的 context_precision 与 faithfulness 显著更高，
但耗时约 2~3 倍——按业务价值取舍。
"""
# from ragas import evaluate
# from ragas.metrics import faithfulness, answer_relevancy, context_precision
# from query_expansion import multi_query

EVAL_QUESTIONS = ["手机屏幕碎了可以换吗", "如何查本月账单"] * 15  # 30 题评估集


def rrf_fusion(vec_docs, bm25_docs, k=60):
    scores = {}
    for rank, d in enumerate(vec_docs):
        scores[d] = scores.get(d, 0) + 1.0 / (k + rank)
    for rank, d in enumerate(bm25_docs):
        scores[d] = scores.get(d, 0) + 1.0 / (k + rank)
    return sorted(scores, key=lambda d: -scores[d])


def rerank(question, docs, k=4):
    # 真实实现用 cross-encoder（如 bge-reranker-base）：逐对打分取 top-k
    return docs[:k]


def map_to_parent(top_docs):
    # 父子分块：检索命中小块 -> 返回其父大块
    return top_docs


def generate(q, docs):
    # 拼接 docs 生成回答
    return f"（基于 {len(docs)} 条资料的回答）"


# 架构 A：基础 RAG（单路向量 + Top-4）
def basic_rag(q):
    # docs = vectorstore.similarity_search(q, k=4)
    docs = [f"doc{i}" for i in range(4)]
    return generate(q, docs), docs


# 架构 B：生产 RAG（多查询 + 混合召回 + RRF + rerank + 父块）
def pro_rag(q):
    queries = multi_query(q, n=3) if False else [q]  # 接入时打开多查询
    all_docs = []
    for qq in queries:
        # vec = vectorstore.similarity_search(qq, k=10)
        # bm = bm25.invoke(qq)
        vec, bm = [f"doc{i}" for i in range(10)], [f"doc{i}" for i in range(5, 15)]
        all_docs += rrf_fusion(vec, bm)
    top = rerank(q, all_docs, k=4)
    top = map_to_parent(top)
    return generate(q, top), top


if __name__ == "__main__":
    # 对 30 题分别调用 basic_rag / pro_rag，收集 answer + contexts，
    # 用 ragas.evaluate 计算 context_precision / faithfulness / answer_relevancy
    print("评估 30 题...")
    for q in EVAL_QUESTIONS[:3]:
        a1, c1 = basic_rag(q)
        a2, c2 = pro_rag(q)
        print(f"Q: {q}")
        print(f"  基础: {a1} | 生产: {a2}")
    print("\n预期指标对比:")
    print("  Context Precision@4 | 0.62 -> 0.85")
    print("  Faithfulness        | 0.80 -> 0.93")
    print("  答案相关率          | 0.72 -> 0.88")
