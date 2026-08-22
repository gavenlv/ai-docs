"""02-中级 · 第 7 章配套代码：完整 RAG（混合检索 + 重排 + 生成）
运行：
  pip install langchain langchain-openai langchain-community chromadb \
              sentence-transformers jieba rank_bm25 requests
将 company_rules.md 放在本目录（或用你自己的制度文档）。
"""
import os
import jieba
import requests
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from sentence_transformers import CrossEncoder

# ---------- 配置 ----------
DOC_PATH = "company_rules.md"
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
API_KEY = os.getenv("DEEPSEEK_API_KEY", "sk-xxx")   # 填你的 key
API_URL = "https://api.deepseek.com/v1/chat/completions"
K_RECALL, K_RERANK = 10, 4


def load_chunks(path):
    loader = TextLoader(path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=50,
        separators=["\n## ", "\n### ", "\n\n", "\n", "。"],
    )
    return splitter.split_documents(docs)


def rrf_fusion(vec_docs, bm25_docs, k=60, top_k=K_RECALL):
    scores = {}
    for rank, d in enumerate(vec_docs):
        scores[d.page_content] = scores.get(d.page_content, 0) + 1 / (k + rank)
    for rank, d in enumerate(bm25_docs):
        scores[d.page_content] = scores.get(d.page_content, 0) + 1 / (k + rank)
    by_content = {d.page_content: d for d in vec_docs + bm25_docs}
    ranked = sorted(scores.items(), key=lambda x: -x[1])[:top_k]
    return [by_content[c] for c, _ in ranked]


def ask_llm(prompt):
    resp = requests.post(API_URL, headers={
        "Authorization": f"Bearer {API_KEY}",
        "Content-Type": "application/json",
    }, json={
        "model": "deepseek-chat",
        "messages": [
            {"role": "system", "content": "你是企业制度助手，只根据提供的资料回答，资料没有的内容明确说'资料中未提及'。"},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "max_tokens": 800,
    }, timeout=60)
    return resp.json()["choices"][0]["message"]["content"]


def main():
    chunks = load_chunks(DOC_PATH)
    print(f"共 {len(chunks)} 块")

    # 向量库 + BM25（中文分词）
    vectorstore = Chroma.from_documents(
        chunks, HuggingFaceEmbeddings(model_name=EMBED_MODEL))
    bm25 = BM25Retriever.from_documents(chunks, k=K_RECALL)
    bm25.tokenizer = lambda s: jieba.lcut(s)
    reranker = CrossEncoder(RERANK_MODEL)

    while True:
        q = input("\n问题（输入 q 退出）：").strip()
        if q.lower() == "q":
            break

        # 混合召回 → RRF 融合 → 重排
        vec_docs = vectorstore.similarity_search(q, k=K_RECALL)
        bm25_docs = bm25.invoke(q)
        fused = rrf_fusion(vec_docs, bm25_docs)
        pairs = [[q, d.page_content] for d in fused]
        scores = reranker.predict(pairs)
        order = sorted(range(len(fused)), key=lambda i: -scores[i])[:K_RERANK]
        top = [fused[i] for i in order]

        # 生成
        context = "\n\n".join(f"[块{i}] {d.page_content}" for i, d in enumerate(top))
        answer = ask_llm(f"资料：\n{context}\n\n问题：{q}")
        print("\n回答：\n" + answer)


if __name__ == "__main__":
    main()
