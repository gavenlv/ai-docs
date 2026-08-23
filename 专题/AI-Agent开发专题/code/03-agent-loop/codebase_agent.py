# 专题/AI-Agent开发专题/code/03-agent-loop/codebase_agent.py
"""Codebase Agent：代码感知、检索问答、安全修改。

能力：
1. index_repo  —— 用 Path.glob 索引目录下 .py 文件，按函数/类切块（符号级切片）；
2. search     —— 关键词打分检索（无需 embeddings，离线可跑）；
3. ask        —— 检索相关片段 + LLM 回答（需要 DEEPSEEK_API_KEY）；
4. 安全修改    —— 只读为主：diff 预览 → 人工确认 → 才写盘（demo_patch 演示）。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python codebase_agent.py index                          # 索引摘要（离线）
    python codebase_agent.py ask "这个目录里有哪些工具函数？"  # LLM 问答（需 Key）
    python codebase_agent.py patch-demo --auto-approve       # 安全修改流程演示
"""
import difflib
import json
import re
import sys
from pathlib import Path

# 复用第 01 章 llm_client（同仓库内，路径相对稳定）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))
from llm_client import LLMClient  # noqa: E402

MAX_BLOCK_LINES = 80   # 单块最大行数（超长文件二次切片）


# ---------------------------------------------------------------- 1. 索引与切片

def _split_blocks(lines: list[str]) -> list[tuple[int, int]]:
    """按函数/类定义行切块，返回 [(起始行, 结束行)]（1-based，含尾）。"""
    starts = [i for i, ln in enumerate(lines)
              if re.match(r"\s*(async\s+def|def|class)\s+\w+", ln)]
    blocks = []
    for idx, s in enumerate(starts):
        end = starts[idx + 1] if idx + 1 < len(starts) else len(lines)
        blocks.append((s + 1, end))
    if not blocks:                      # 没有函数/类的文件：整文件一块
        blocks = [(1, len(lines))] if lines else []
    # 超长块二次切片，保证单块不超过 MAX_BLOCK_LINES 行
    final = []
    for s, e in blocks:
        while e - s + 1 > MAX_BLOCK_LINES:
            final.append((s, s + MAX_BLOCK_LINES - 1))
            s += MAX_BLOCK_LINES
        final.append((s, e))
    return final


def index_repo(root: str | Path = ".") -> list[dict]:
    """索引目录下所有 .py 文件，返回切片列表（含文件路径/行号/文本/符号名）。"""
    root = Path(root)
    chunks = []
    for path in sorted(root.glob("**/*.py")):
        if "__pycache__" in path.parts:
            continue
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except (UnicodeDecodeError, OSError):
            continue
        for s, e in _split_blocks(lines):
            text = "\n".join(lines[s - 1:e])
            symbols = re.findall(r"\b(?:def|class)\s+(\w+)", text)
            chunks.append({
                "file": str(path),
                "start": s,
                "end": e,
                "symbols": symbols,
                "text": text,
            })
    return chunks


# ---------------------------------------------------------------- 2. 关键词检索

def _tokenize(query: str) -> list[str]:
    """查询分词：中英文单词（函数名、类名、中文关键词）。"""
    return [t.lower() for t in re.findall(r"[A-Za-z_]\w*|[\u4e00-\u9fff]+", query)]


def search(chunks: list[dict], query: str, top_k: int = 3) -> list[dict]:
    """关键词打分检索：命中函数名/类名加权，正文命中计次。"""
    tokens = _tokenize(query)
    scored = []
    for c in chunks:
        score = 0
        lower_text = c["text"].lower()
        for t in tokens:
            if t in c["symbols"]:
                score += 5                              # 符号命中权重最高
            score += lower_text.count(t)                # 正文命中
        if score > 0:
            c = dict(c)
            c["score"] = score
            scored.append(c)
    scored.sort(key=lambda x: x["score"], reverse=True)
    return scored[:top_k]


# ---------------------------------------------------------------- 3. LLM 问答

def ask(llm: LLMClient, query: str, root: str | Path = ".", top_k: int = 3) -> str:
    """检索相关代码片段 → 组装上下文 → LLM 回答。"""
    chunks = index_repo(root)
    hits = search(chunks, query, top_k=top_k)
    if not hits:
        return f"在 {root} 下未检索到与「{query}」相关的代码。"

    print(f"[检索] 命中 {len(hits)} 个代码块:")
    for h in hits:
        print(f"  - {h['file']}:{h['start']}-{h['end']} 符号={h['symbols']} 得分={h['score']}")

    context = "\n\n".join(
        f"### 文件 {h['file']} 第 {h['start']}-{h['end']} 行\n```python\n{h['text']}\n```"
        for h in hits
    )
    prompt = (
        "你是一个 Codebase Agent。只能基于下方提供的代码片段回答，禁止编造不存在的代码。\n"
        "若片段不足以回答，明确说明缺少什么。\n\n"
        f"代码片段：\n{context}\n\n问题：{query}"
    )
    return llm.chat([{"role": "user", "content": prompt}], temperature=0, max_tokens=600)


# ---------------------------------------------------------------- 4. 安全修改流程

def preview_patch(path: str | Path, old: str, new: str) -> str:
    """基于 difflib 生成 unified diff 预览（不写盘）。"""
    path = Path(path)
    content = path.read_text(encoding="utf-8")
    new_content = content.replace(old, new, 1)
    diff = difflib.unified_diff(
        content.splitlines(), new_content.splitlines(),
        fromfile=str(path), tofile=str(path), lineterm="")
    return "\n".join(diff)


def apply_patch(path: str | Path, old: str, new: str,
                dry_run: bool = False, confirm: bool = True) -> bool:
    """安全应用修改：diff 预览 → 人工确认 → 才写盘。返回是否已写入。"""
    path = Path(path)
    content = path.read_text(encoding="utf-8")
    if old not in content:
        print(f"[拒绝] 未在 {path} 中找到目标文本，不进行任何修改")
        return False

    diff = preview_patch(path, old, new)
    print(f"\n========== diff 预览（{path}） ==========")
    print(diff)
    print("=" * 50)

    if dry_run:
        print("[dry-run] 只预览，未写盘")
        return False
    if confirm:
        choice = input("确认应用此修改？(y=应用 / n=放弃): ").strip().lower()
        if choice not in ("y", "yes", "应用"):
            print("[已放弃] 未写盘")
            return False
    path.write_text(content.replace(old, new, 1), encoding="utf-8")
    print("[已应用] 修改已写入文件")
    return True


def demo_patch(auto_approve: bool = False) -> None:
    """演示：在系统临时目录对示例文件走完整『diff 预览 → 确认 → 应用』流程。"""
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "example.py"
        target.write_text("def add(a: int, b: int) -> int:\n    return a + b\n", encoding="utf-8")
        print(f"[演示] 目标文件（临时）: {target}")
        apply_patch(
            target,
            old="    return a + b",
            new="    return a + b  # 人工确认后的修改",
            confirm=not auto_approve,
        )
        print("\n[演示] 修改后文件内容:")
        print(target.read_text(encoding="utf-8"))
        print("[演示] 临时目录已自动清理，仓库代码零污染")


# ---------------------------------------------------------------- 入口

def main() -> None:
    args = sys.argv[1:]
    cmd = args[0] if args else "index"
    root = "."

    if cmd == "index":
        if len(args) > 1:
            root = args[1]
        chunks = index_repo(root)
        print(f"[索引] {root} 下共 {len(chunks)} 个代码块:")
        for c in chunks[:10]:
            print(f"  - {c['file']}:{c['start']}-{c['end']} {c['symbols']}")
        if len(chunks) > 10:
            print(f"  ... 其余 {len(chunks) - 10} 块省略")

    elif cmd == "ask":
        if len(args) < 2:
            print("用法: python codebase_agent.py ask \"问题\" [目录]")
            return
        query = args[1]
        if len(args) > 2:
            root = args[2]
        llm = LLMClient("deepseek")
        answer = ask(llm, query, root)
        print(f"\n===== 回答 =====\n{answer}")

    elif cmd == "patch-demo":
        demo_patch(auto_approve="--auto-approve" in args)

    else:
        print(__doc__)


if __name__ == "__main__":
    main()
