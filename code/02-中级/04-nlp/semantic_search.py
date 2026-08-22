"""02-中级 · 第 4 章配套代码：语义检索 pipeline
运行：pip install sentence-transformers faiss-cpu
"""
from sentence_transformers import SentenceTransformer
import numpy as np
import faiss


def main():
    # 1. 加载中文句子向量模型（首次自动下载）
    model = SentenceTransformer("BAAI/bge-small-zh-v1.5")

    # 2. 文档库
    docs = [
        "员工每年享有 15 天带薪年假，须提前一周申请。",
        "报销需在消费后 30 天内提交，附发票原件。",
        "工作满一年的员工可申请内部转岗，需部门经理同意。",
        "加班需提前报备，工作日加班按 1.5 倍工资计算。",
        "员工体检每年一次，由公司统一安排。",
    ]

    # 3. 编码 + 建索引（bge 检索建议加指令前缀）
    prefix = "为这个句子生成表示以用于检索相关文章："
    doc_vecs = model.encode([prefix + d for d in docs], normalize_embeddings=True)
    index = faiss.IndexFlatIP(doc_vecs.shape[1])   # 归一化后内积 = 余弦
    index.add(doc_vecs)

    # 4. 查询
    queries = ["我想休年假，怎么申请？", "加班费怎么算？", "公司有体检福利吗？"]
    for q in queries:
        q_vec = model.encode([prefix + q], normalize_embeddings=True)
        scores, idxs = index.search(q_vec, k=2)
        print(f"\n问题：{q}")
        for i, s in zip(idxs[0], scores[0]):
            print(f"  相似度 {s:.3f} → {docs[i]}")


if __name__ == "__main__":
    main()
