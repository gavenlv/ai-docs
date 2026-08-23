# 专题/AI-Agent开发专题/code/04-context-memory/codebase_rag.py
"""Codebase RAG：代码切块 + 符号索引 + 关键词/向量双通道检索 + 跨文件问答。

与普通 RAG 的差异：代码里"符号"（函数名、类名、import、参数）比自然语言
更像检索锚点——问"谁负责解析配置文件"，命中 `def parse_config` 比命中
大段正文更有价值。因此这里同时建两套索引：
- 符号索引：函数/类/方法名（小写）→ 所在代码块；
- 内容索引：切块文本 → n-gram 向量（复用 long_term_memory.NGramVectorizer）。

检索时双通道打分融合：0.5 * 向量相似度 + 0.3 * 符号命中 + 0.2 * 关键词命中。
问答阶段把 top-k 代码块 + 问题组装成 Prompt 交给 LLM（需要 DEEPSEEK_API_KEY）；
不配置 Key 也能跑通"切块 + 检索"演示（__main__ 不依赖 LLM）。

用法：
    index = CodebaseIndex(root=".")
    index.build()                        # 递归索引 .py 文件
    for r in index.search("上下文预算", top_k=3): print(r)
    print(ask(index, "context_budget 里谁负责历史截断？"))   # 需要 Key
"""
import ast
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

from openai import OpenAI

from long_term_memory import NGramVectorizer   # 复用内置轻量向量（同目录模块）

_SKIP_DIRS = {"__pycache__", ".venv", "venv", "node_modules", ".git", "dist", "build"}


# ==================== 代码切块 ====================
@dataclass
class CodeChunk:
    file: str        # 相对路径（正斜杠）
    symbol: str      # 函数/类名；模块级为 <module>
    kind: str        # function / class / module
    start: int       # 起始行号（1-based）
    end: int         # 结束行号
    signature: str   # def/class 签名行，或模块 docstring 首句
    content: str     # 代码原文


class PythonChunker:
    """用 AST 把 Python 文件切成"函数/类/模块"粒度的代码块。"""

    def __init__(self, max_chars: int = 2000):
        self.max_chars = max_chars   # 单块最大字符数（防超长类块撑爆窗口）
        self._src = ""

    def chunk_file(self, path: Path, root: Path) -> List[CodeChunk]:
        try:
            self._src = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            return []
        try:
            tree = ast.parse(self._src)
        except SyntaxError:
            return []
        rel = str(path.relative_to(root)).replace("\\", "/")
        chunks: List[CodeChunk] = []
        # 模块级 docstring 作为一个整体语义块
        doc = ast.get_docstring(tree)
        if doc:
            first = doc.strip().splitlines()[0][:80]
            chunks.append(CodeChunk(
                file=rel, symbol="<module>", kind="module",
                start=1, end=min(len(self._src.splitlines()), 20),
                signature=first, content=doc.strip()[:self.max_chars]))
        for node in tree.body:
            self._collect(node, chunks, rel, parent="<module>")
        return chunks

    def _collect(self, node, chunks: List[CodeChunk], rel: str,
                 parent: str = "<module>") -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            seg = ast.get_source_segment(self._src, node) or ""
            args = ", ".join(a.arg for a in node.args.args)
            name = node.name if parent == "<module>" else f"{parent}.{node.name}"
            chunks.append(CodeChunk(
                file=rel, symbol=name, kind="function",
                start=node.lineno, end=node.end_lineno or node.lineno,
                signature=f"def {node.name}({args})",
                content=seg[:self.max_chars]))
        elif isinstance(node, ast.ClassDef):
            seg = ast.get_source_segment(self._src, node) or ""
            chunks.append(CodeChunk(
                file=rel, symbol=node.name, kind="class",
                start=node.lineno, end=node.end_lineno or node.lineno,
                signature=f"class {node.name}", content=seg[:self.max_chars]))
            for sub in node.body:
                self._collect(sub, chunks, rel, parent=node.name)


# ==================== 代码库索引与检索 ====================
class CodebaseIndex:
    """代码库索引：切块 + 符号表 + 向量化 + 双通道检索。"""

    def __init__(self, root: str = ".", vectorizer: Optional[NGramVectorizer] = None):
        self.root = Path(root).resolve()
        self.chunks: List[CodeChunk] = []
        self.vectorizer = vectorizer or NGramVectorizer(n=3)
        self.symbol_index: Dict[str, List[int]] = {}   # 符号小写 → 块下标列表

    def build(self) -> int:
        """递归索引 root 下所有 .py 文件，返回切块总数。"""
        chunker = PythonChunker()
        for f in sorted(self.root.rglob("*.py")):
            if any(part in _SKIP_DIRS for part in f.parts):
                continue
            self.chunks.extend(chunker.chunk_file(f, self.root))
        # 向量化：在全量切块上 fit（得到 IDF）
        self.vectorizer.fit([c.content for c in self.chunks])
        # 符号索引：函数/类名 + 签名/头部标识符 → 块
        for i, c in enumerate(self.chunks):
            self.symbol_index.setdefault(c.symbol.split(".")[-1].lower(), []).append(i)
            for kw in re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}", c.signature):
                self.symbol_index.setdefault(kw.lower(), []).append(i)
        return len(self.chunks)

    def search(self, query: str, top_k: int = 5) -> List[dict]:
        """双通道检索：0.5 向量 + 0.3 符号 + 0.2 关键词。"""
        qv = self.vectorizer.transform(query)
        q_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored = []
        for i, c in enumerate(self.chunks):
            vec = self.vectorizer.cosine(qv, self.vectorizer.transform(c.content))
            sym = self._symbol_hit(c, q_terms)
            kw = self._keyword_hit(c, q_terms)
            scored.append((0.5 * vec + 0.3 * sym + 0.2 * kw, i))
        scored.sort(key=lambda x: x[0], reverse=True)
        results = []
        for score, i in scored[:top_k]:
            c = self.chunks[i]
            results.append({
                "file": c.file, "symbol": c.symbol, "kind": c.kind,
                "lines": f"{c.start}-{c.end}", "signature": c.signature,
                "content": c.content[:1200], "score": round(score, 4),
            })
        return results

    def _symbol_hit(self, c: CodeChunk, q_terms: set) -> float:
        """符号命中：查询词出现在函数/类名里（代码 RAG 最强信号）。"""
        sym = c.symbol.lower()
        hits = sum(1 for t in q_terms if t in sym and len(t) >= 2)
        return min(hits, 1.0)

    def _keyword_hit(self, c: CodeChunk, q_terms: set) -> float:
        """关键词命中：查询词出现在代码正文（去符号后）。"""
        body = set(re.sub(r"\W+", " ", c.content[:800]).lower().split())
        hits = len(body & q_terms)
        return min(hits / 3, 1.0)


# ==================== 跨文件问答 ====================
def default_llm(prompt: str, temperature: float = 0.2, max_tokens: int = 800) -> str:
    """默认 LLM 调用：DeepSeek（OpenAI 兼容）。"""
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    resp = client.chat.completions.create(
        model="deepseek-chat", messages=[{"role": "user", "content": prompt}],
        temperature=temperature, max_tokens=max_tokens)
    return resp.choices[0].message.content or ""


def ask(index: CodebaseIndex, question: str, top_k: int = 5) -> str:
    """跨文件问答：检索 top-k 块 → 组装上下文 → LLM 回答。"""
    results = index.search(question, top_k=top_k)
    if not results:
        return "（代码库中没有检索到相关内容）"
    context = "\n\n".join(
        f"--- {r['file']} :: {r['symbol']}（{r['lines']} 行）\n{r['content']}"
        for r in results)
    prompt = (
        "你是代码库问答助手。基于下面检索到的代码片段回答用户问题。\n"
        "要求：引用具体文件与函数/类名；片段中没有的信息明确说'未找到'，不要编造。\n\n"
        f"# 检索到的代码片段\n{context}\n\n# 用户问题\n{question}")
    return default_llm(prompt)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent   # 默认索引本目录（本章全部代码）
    index = CodebaseIndex(root=str(root))
    n = index.build()
    print(f"已索引 {n} 个代码块（目录：{root}）\n")

    for q in ["上下文预算管理", "长期记忆写入和召回", "代码怎么切块"]:
        print(f"== 问题：{q} ==")
        for r in index.search(q, top_k=2):
            print(f"  [{r['score']}] {r['file']} :: {r['symbol']} ({r['lines']})")
        print()

    # 需要 DEEPSEEK_API_KEY 的跨文件问答（演示）
    if os.environ.get("DEEPSEEK_API_KEY"):
        print("== LLM 跨文件问答 ==")
        print(ask(index, "context_budget.py 里历史消息超长时怎么处理？"))
    else:
        print("（未设置 DEEPSEEK_API_KEY，跳过 LLM 问答演示；检索部分已可运行）")
