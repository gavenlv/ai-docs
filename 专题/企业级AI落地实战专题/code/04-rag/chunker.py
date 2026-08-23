# -*- coding: utf-8 -*-
"""切块器: 固定长度+滑动窗口 / 语义切块(段落) / 父子切块 + 元数据。

企业级要点:
- 每个块携带元数据: doc_id / title / section / perm(权限) / hash(指纹);
- 父子切块: 段=父块(用于生成), 段内滑动窗口=子块(用于检索),
  子块记录 parent_id 以便命中后取父块上下文;
- hash 指纹用于增量同步(kb_sync)判断文档是否变更。

运行: python chunker.py
"""
from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import List, Optional


def _sha(text: str, n: int = 8) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:n]


@dataclass
class Chunk:
    text: str
    doc_id: str
    title: str
    section: str = ""
    perm: str = "public"            # 权限标签: public / finance / it ...
    chunk_id: str = ""
    parent_id: Optional[str] = None  # 父子切块时, 所属父块 id
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not self.chunk_id:
            self.chunk_id = f"{self.doc_id}:{_sha(self.text)}"
        self.meta.setdefault("hash", _sha(self.text))
        self.meta.setdefault("len", len(self.text))

    def __repr__(self) -> str:  # 演示用简写
        return f"<{self.chunk_id} {self.title}/{self.section} perm={self.perm}>"


# ---------------- 三种切块策略 ----------------

def chunk_fixed(text: str, chunk_size: int = 200, overlap: int = 30) -> List[str]:
    """固定长度 + 滑动窗口(按字符数)。"""
    text = re.sub(r"\s+", " ", text).strip()
    if len(text) <= chunk_size:
        return [text] if text else []
    chunks, step = [], chunk_size - overlap
    for i in range(0, len(text), step):
        chunks.append(text[i:i + chunk_size])
        if i + chunk_size >= len(text):
            break
    return chunks


def _split_sentences(text: str) -> List[str]:
    """按句末标点拆句(保留标点)。"""
    parts = re.split(r"(?<=[。！？；])", text)
    return [p.strip() for p in parts if p.strip()]


def chunk_semantic(text: str, max_len: int = 300) -> List[str]:
    """语义切块: 按空行分段落, 段过长再按句子合并(不切断句子)。"""
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    chunks: List[str] = []
    for para in paras:
        if len(para) <= max_len:
            chunks.append(para)
            continue
        buf, cur = "", 0
        for sent in _split_sentences(para):
            if cur + len(sent) > max_len and buf:
                chunks.append(buf)
                buf, cur = "", 0
            buf += sent
            cur += len(sent)
        if buf:
            chunks.append(buf)
    return chunks


def chunk_parent_child(text: str, chunk_size: int = 200,
                       overlap: int = 30) -> List[tuple]:
    """父子切块: 返回 [(父块text, 子块text), ...] 段落级父子映射。"""
    result = []
    paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
    for para in paras:
        if len(para) <= chunk_size:
            result.append((para, para))
        else:
            for sub in chunk_fixed(para, chunk_size, overlap):
                result.append((para, sub))
    return result


# ---------------- 统一入口 ----------------

def chunk_document(text: str, doc_id: str, title: str = "",
                   perm: str = "public", strategy: str = "parent_child",
                   chunk_size: int = 200, overlap: int = 30) -> List[Chunk]:
    """把一篇文档切成带元数据的 Chunk 列表。"""
    title = title or doc_id
    chunks: List[Chunk] = []

    def mk(text: str, section: str, parent_id: Optional[str] = None) -> Chunk:
        return Chunk(text=text, doc_id=doc_id, title=title, section=section,
                     perm=perm, parent_id=parent_id)

    if strategy == "fixed":
        for i, c in enumerate(chunk_fixed(text, chunk_size, overlap)):
            chunks.append(mk(c, section=f"段{i}"))
    elif strategy == "semantic":
        for i, c in enumerate(chunk_semantic(text)):
            chunks.append(mk(c, section=f"段{i}"))
    else:  # parent_child
        pairs = chunk_parent_child(text, chunk_size, overlap)
        for i, (parent, child) in enumerate(pairs):
            parent_chunk = mk(parent, section=f"段{i + 1}")
            parent_chunk.chunk_id = f"{doc_id}:parent:{i + 1}"
            parent_chunk.meta["role"] = "parent"
            if parent == child:
                chunks.append(parent_chunk)         # 单块: 既当父也当子
                continue
            child_chunk = mk(child, section=f"段{i + 1}", parent_id=parent_chunk.chunk_id)
            child_chunk.meta["role"] = "child"
            chunks.append(parent_chunk)
            chunks.append(child_chunk)
    return chunks


# ---------------- 演示 ----------------

SAMPLE = """公司报销制度
员工报销需提交发票与报销单。报销单需注明事由、金额与日期。
差旅费报销需额外附上行程单与住宿发票。交通费凭票实报实销。

请假制度
员工请假需提前一天在 OA 提交申请。病假超过三天需提供医院证明。
年假按入职年限计算，入职满一年享五天年假。

信息安全规范
员工电脑须安装公司统一终端防护软件，禁止私自卸载。
重要文件传输须使用公司加密网盘，禁止使用个人网盘传输含客户信息的文件。
"""


def demo() -> None:
    print("=" * 60)
    print("切块演示: 三种策略 + 元数据 (doc_id=d001, 权限=finance)")
    print("=" * 60)
    for strategy in ("fixed", "semantic", "parent_child"):
        chunks = chunk_document(SAMPLE, doc_id="d001", title="员工手册",
                                perm="finance", strategy=strategy,
                                chunk_size=40, overlap=10)
        parents = [c for c in chunks if c.meta.get("role") == "parent"]
        children = [c for c in chunks if c.meta.get("role") == "child"]
        print(f"\n[strategy={strategy}] 共 {len(chunks)} 块 "
              f"(父块 {len(parents)} / 子块 {len(children)})")
        for c in chunks[:3]:
            print(f"  {c.chunk_id} | {c.meta.get('role', '-')} | "
                  f"{c.title}/{c.section} | perm={c.perm} | {c.text[:20]}...")
        if strategy == "parent_child":
            child = children[0]
            parent = next(c for c in chunks if c.chunk_id == child.parent_id)
            print(f"  子块命中示例: {child.chunk_id} → 父块 {parent.chunk_id} "
                  f"(长度 {len(parent.text)} 字, 供生成引用)")


if __name__ == "__main__":
    demo()
