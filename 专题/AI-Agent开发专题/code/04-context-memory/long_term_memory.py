# 专题/AI-Agent开发专题/code/04-context-memory/long_term_memory.py
"""长期记忆（跨会话）：轻量向量记忆库，写入 → 召回 → 更新 → 失效。

关键点：DeepSeek 目前没有 embeddings 接口，因此本章内置一个
**开箱即用的向量实现**——字符 n-gram 特征 + TF-IDF 加权 + 余弦相似度，
不依赖任何外部 embedding API，`pip install openai pydantic` 后即可运行。

同时提供可选配置 OpenAICompatibleEmbeddings：接入 OpenAI 兼容的
embeddings API（如 Qwen 百炼 dashscope 的 text-embedding-v3，或本地部署
的 embedding 服务）。配置后检索自动切换为"embedding 向量 + 关键词"混合打分。

记忆生命周期：写入(add) → 召回(search) → 更新(update) → 失效(forget)。
支持 JSON 文件持久化，跨会话加载。

用法：
    store = MemoryStore(path="memory.json")
    store.add("用户小明偏好用中文回复", tags=["用户偏好"])
    for r in store.search("喜欢用什么语言回复", top_k=2):
        print(r["score"], r["content"])
"""
import json
import math
import os
import re
import time
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


# ==================== 内置轻量向量 ====================
class NGramVectorizer:
    """字符 n-gram + TF-IDF 加权 + 余弦相似度（无需外部 embedding API）。

    中文场景下字符 n-gram 天然能捕获"词语级"信息（如 bigram "部署"），
    且对拼写变体鲁棒；适合记忆/代码这类短文本的相似度召回。
    """

    def __init__(self, n: int = 3):
        self.n = n
        self.idf: Dict[str, float] = {}
        self._fit_done = False

    def _grams(self, text: str) -> List[str]:
        text = re.sub(r"\s+", "", text)
        if len(text) <= self.n:
            return [text] if text else []
        return [text[i:i + self.n] for i in range(len(text) - self.n + 1)]

    def fit(self, texts: List[str]) -> "NGramVectorizer":
        """在全量记忆上统计文档频率，得到 IDF 权重。"""
        df: Counter = Counter()
        for t in texts:
            df.update(set(self._grams(t)))
        n_docs = max(len(texts), 1)
        self.idf = {g: math.log((1 + n_docs) / (1 + c)) + 1.0 for g, c in df.items()}
        self._fit_done = True
        return self

    def transform(self, text: str) -> Dict[str, float]:
        """文本 → TF-IDF 加权特征向量（稀疏 dict 表示）。"""
        tf = Counter(self._grams(text))
        if not tf:
            return {}
        if not self._fit_done:            # 未 fit 时退化为纯词频（单文档场景）
            return dict(tf)
        return {g: tf[g] * self.idf.get(g, 1.0) for g in tf}

    @staticmethod
    def cosine(a: Dict[str, float], b: Dict[str, float]) -> float:
        if not a or not b:
            return 0.0
        dot = sum(a[g] * b[g] for g in a if g in b)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0


# ==================== 可选：OpenAI 兼容 embeddings ====================
class OpenAICompatibleEmbeddings:
    """可选接入 OpenAI 兼容 embeddings API。

    DeepSeek 暂无 embeddings 接口。可用：
    - Qwen 百炼 dashscope：base_url="https://dashscope.aliyuncs.com/compatible-mode/v1"，
      模型 "text-embedding-v3"（需 DASHSCOPE_API_KEY）；
    - 本地部署的 embedding 服务（如 Xinference / Ollama，只要兼容 /embeddings 协议）。
    未配置时 MemoryStore 自动使用内置 NGramVectorizer，无需任何外部 API。
    """

    def __init__(self, base_url: str, api_key: str, model: str = "text-embedding-v3"):
        self.base_url = base_url
        self.api_key = api_key
        self.model = model

    def embed(self, text: str) -> List[float]:
        from openai import OpenAI   # 延迟导入，避免未配置时强依赖
        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        resp = client.embeddings.create(model=self.model, input=text)
        return resp.data[0].embedding

    @staticmethod
    def cosine(a: List[float], b: List[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb) if na and nb else 0.0


# ==================== 记忆条目与记忆库 ====================
class MemoryItem(BaseModel):
    id: str
    content: str
    tags: List[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    access_count: int = 0


class MemoryStore:
    """长期记忆库：写入 / 召回 / 更新 / 失效 / JSON 持久化。"""

    def __init__(self, vectorizer: Optional[NGramVectorizer] = None,
                 embeddings: Optional[OpenAICompatibleEmbeddings] = None,
                 path: Optional[str] = None):
        self.items: List[MemoryItem] = []
        self.vectorizer = vectorizer or NGramVectorizer(n=3)
        self.embeddings = embeddings
        self.path = path
        self._emb_cache: Dict[str, List[float]] = {}

    # ---------- 写入 ----------
    def add(self, content: str, tags: Optional[List[str]] = None) -> str:
        item = MemoryItem(id=f"mem_{int(time.time() * 1000)}_{len(self.items)}",
                          content=content, tags=tags or [])
        self.items.append(item)
        self._rebuild_index()
        self._save()
        return item.id

    # ---------- 召回 ----------
    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """双通道召回：embedding/向量相似度 0.7 + 关键词重叠 0.3。"""
        q_terms = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z_][A-Za-z0-9_]{2,}", query))
        scored = []
        for it in self.items:
            if self.embeddings:
                vec_score = OpenAICompatibleEmbeddings.cosine(
                    self._embed(query), self._embed(it.content))
            else:
                vec_score = self.vectorizer.cosine(
                    self.vectorizer.transform(query),
                    self.vectorizer.transform(it.content))
            kw = set(re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z_][A-Za-z0-9_]{2,}", it.content))
            overlap = len(kw & q_terms) / max(len(q_terms), 1)
            scored.append((it, 0.7 * vec_score + 0.3 * overlap))
        scored.sort(key=lambda x: x[1], reverse=True)
        results = []
        for it, score in scored[:top_k]:
            it.access_count += 1
            results.append({"id": it.id, "content": it.content,
                            "tags": it.tags, "score": round(score, 4)})
        self._save()
        return results

    # ---------- 更新 / 失效 ----------
    def update(self, mem_id: str, new_content: str,
               tags: Optional[List[str]] = None) -> bool:
        """记忆覆盖更新：同一 id 换新内容，updated_at 刷新。"""
        for it in self.items:
            if it.id == mem_id:
                it.content = new_content
                if tags is not None:
                    it.tags = tags
                it.updated_at = time.time()
                self._rebuild_index()
                self._save()
                return True
        return False

    def forget(self, mem_id: str) -> bool:
        before = len(self.items)
        self.items = [it for it in self.items if it.id != mem_id]
        self._rebuild_index()
        self._save()
        return len(self.items) < before

    # ---------- 持久化 ----------
    def _save(self) -> None:
        if not self.path:
            return
        data = {"items": [it.model_dump() for it in self.items]}
        Path(self.path).write_text(
            json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str) -> "MemoryStore":
        """从 JSON 恢复记忆库（跨会话）。"""
        store = cls(path=path)
        if Path(path).exists():
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            store.items = [MemoryItem(**d) for d in data.get("items", [])]
            store._rebuild_index()
        return store

    # ---------- 内部 ----------
    def _embed(self, text: str) -> List[float]:
        if text not in self._emb_cache:
            self._emb_cache[text] = self.embeddings.embed(text)
        return self._emb_cache[text]

    def _rebuild_index(self) -> None:
        """新增/更新记忆后重建 IDF，让新记忆参与检索。"""
        if not self.items:
            self.vectorizer.idf = {}
            self.vectorizer._fit_done = False
            self._emb_cache.clear()
            return
        self.vectorizer.fit([it.content for it in self.items])
        self._emb_cache.clear()


if __name__ == "__main__":
    demo_path = os.path.join(os.path.dirname(__file__), "memory_demo.json")
    store = MemoryStore(path=demo_path)

    store.add("用户小明喜欢 Python 和 FastAPI，讨厌 Java 的繁琐配置。", tags=["用户偏好"])
    store.add("项目 alpha 采用 Docker + Nginx 部署，服务端口 8080。", tags=["项目"])
    store.add("用户偏好用中文回复，代码注释一律写中文。", tags=["用户偏好"])
    print("已写入 3 条记忆 →", demo_path)

    print("\n== 召回：用户喜欢什么语言 ==")
    for r in store.search("用户喜欢什么编程语言", top_k=2):
        print(f"  [{r['score']}] {r['content']}")

    print("\n== 更新：项目 alpha 部署方式变了 ==")
    store.update(store.items[1].id, "项目 alpha 已迁移到 Kubernetes，镜像仓库 harbor。")
    for r in store.search("项目 alpha 怎么部署", top_k=2):
        print(f"  [{r['score']}] {r['content']}")

    print("\n== 失效：删除一条记忆 ==")
    store.forget(store.items[0].id)
    print("  剩余记忆条数：", len(store.items))

    # 跨会话恢复演示
    restored = MemoryStore.load(demo_path)
    print("\n== 跨会话恢复（load）后召回 ==")
    for r in restored.search("部署方式", top_k=1):
        print(f"  [{r['score']}] {r['content']}")
