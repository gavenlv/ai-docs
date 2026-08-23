"""02-中级 · 第 10 章综合实战：企业制度问答机器人（RAG + FastAPI）
运行：
  1. pip install fastapi uvicorn langchain langchain-community chromadb \
             sentence-transformers jieba rank_bm25 openai
  2. 把制度文档放入 data/rules/*.md
  3. set DEEPSEEK_API_KEY=sk-xxx
  4. uvicorn app:app --host 0.0.0.0 --port 8000
"""
import os
from pathlib import Path

import jieba
from fastapi import FastAPI
from pydantic import BaseModel
from sentence_transformers import CrossEncoder
from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.retrievers import BM25Retriever
from openai import OpenAI

RULES_DIR = Path("data/rules")
EMBED_MODEL = "BAAI/bge-small-zh-v1.5"
RERANK_MODEL = "BAAI/bge-reranker-base"
K_RECALL, K_RERANK = 10, 4
CONF_THRESHOLD = 0.35          # 低于此置信度拒答

client = OpenAI(
    base_url="https://api.deepseek.com",
    api_key=os.getenv("DEEPSEEK_API_KEY", "sk-xxx"),
)

SYSTEM = (
    "你是严谨的企业制度助手。规则："
    "1. 只根据提供的资料回答；"
    "2. 每个观点后标注来源块编号如[块2]；"
    "3. 资料未提及的内容，明确回答'资料中未提及'；"
    "4. 用简洁的要点式回答。"
)


def load_all_chunks():
    chunks = []
    for md in sorted(RULES_DIR.glob("*.md")):
        docs = TextLoader(str(md), encoding="utf-8").load()
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500, chunk_overlap=50,
            separators=["\n## ", "\n### ", "\n\n", "\n", "。"],
        )
        for d in splitter.split_documents(docs):
            d.metadata["source"] = md.name   # 记录来源文件
            chunks.append(d)
    return chunks


class RAGPipeline:
    def __init__(self):
        print("加载文档并建索引...")
        self.chunks = load_all_chunks()
        self.vectorstore = Chroma.from_documents(
            self.chunks, HuggingFaceEmbeddings(model_name=EMBED_MODEL))
        self.bm25 = BM25Retriever.from_documents(self.chunks, k=K_RECALL)
        self.bm25.tokenizer = lambda s: jieba.lcut(s)
        self.reranker = CrossEncoder(RERANK_MODEL)
        print(f"索引完成，共 {len(self.chunks)} 块")

    def recall(self, q):
        """混合召回 + RRF 融合"""
        vec = self.vectorstore.similarity_search(q, k=K_RECALL)
        bm = self.bm25.invoke(q)
        scores = {}
        for rank, d in enumerate(vec):
            scores[d.page_content] = scores.get(d.page_content, 0) + 1 / (60 + rank)
        for rank, d in enumerate(bm):
            scores[d.page_content] = scores.get(d.page_content, 0) + 1 / (60 + rank)
        by_content = {d.page_content: d for d in self.chunks}
        ranked = sorted(scores.items(), key=lambda x: -x[1])[:K_RECALL]
        return [by_content[c] for c, _ in ranked]

    def rerank(self, q, docs):
        pairs = [[q, d.page_content] for d in docs]
        scores = self.reranker.predict(pairs)
        order = sorted(range(len(docs)), key=lambda i: -scores[i])[:K_RERANK]
        return [docs[i] for i in order], scores[order[0]] if order else 0.0

    def run(self, q):
        fused = self.recall(q)
        top, conf = self.rerank(q, fused)
        if conf < CONF_THRESHOLD:          # 拒答
            return {
                "answer": "资料中未提及该内容，请咨询 HR 或行政部。",
                "sources": [],
                "confidence": round(conf, 3),
            }
        context = "\n\n".join(f"[块{i}] {d.page_content}" for i, d in enumerate(top))
        messages = [
            {"role": "system", "content": SYSTEM},
            {"role": "user", "content": f"资料：\n{context}\n\n问题：{q}"},
        ]
        resp = client.chat.completions.create(
            model="deepseek-chat", messages=messages,
            temperature=0.2, max_tokens=800)
        sources = [f"{d.metadata.get('source', '未知')}" for d in top]
        return {
            "answer": resp.choices[0].message.content,
            "sources": sources,
            "confidence": round(conf, 3),
        }


# ---------- FastAPI ----------
app = FastAPI(title="企业制度问答机器人")
pipe = RAGPipeline()               # 启动时一次性初始化


class ChatReq(BaseModel):
    question: str


class ChatResp(BaseModel):
    answer: str
    sources: list
    confidence: float


@app.post("/chat", response_model=ChatResp)
def chat(req: ChatReq):
    return ChatResp(**pipe.run(req.question))


@app.get("/health")
def health():
    return {"status": "ok"}
