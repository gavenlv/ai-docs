# 专题/AI-Agent开发专题/code/07-final-project/memory.py
"""企业知识助手 · 会话记忆封装（短期 + 长期）。

复用：
- 第 04 章 short_term_memory.ShortTermMemory：会话级滚动窗口 +
  滚动摘要 + 关键事实抽取（规则版，零依赖）；
- 第 04 章 long_term_memory.MemoryStore：跨会话长期记忆，
  内置轻量向量（无需 embeddings API），JSON 文件持久化。

本文件把两者封装成 SessionMemory：每次问答后自动更新短期记忆，
并抽取用户偏好/约束类事实写入长期记忆；组装上下文时把长期召回 +
短期摘要/事实拼进 System Prompt。

用法：
    mem = SessionMemory("u-001", memory_path="data/memory_u-001.json")
    mem.add_turn("请记住我叫小明", "好的小明")
    print(mem.system_extra("小明是谁"))
    print(mem.recent_turns())
"""
import sys
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent

if str(_SRC / "04-context-memory") not in sys.path:
    sys.path.insert(0, str(_SRC / "04-context-memory"))
from long_term_memory import MemoryStore  # noqa: E402
from short_term_memory import ShortTermMemory, extract_facts_by_rules  # noqa: E402


class SessionMemory:
    """一个会话的完整记忆：短期（窗口/摘要/事实）+ 长期（向量记忆库）。"""

    def __init__(self, session_id: str = "default",
                 max_turns: int = 6,
                 memory_path: str | None = None):
        self.session_id = session_id
        self.short = ShortTermMemory(max_turns=max_turns, use_llm=False)
        # 长期记忆：路径存在则恢复（跨会话/崩溃恢复）
        self.long = (MemoryStore.load(memory_path) if memory_path
                     else MemoryStore())

    # ---------------- 写入 ----------------
    def add_turn(self, user_text: str, assistant_text: str) -> None:
        """写入一问一答：短期记忆滚动；抽取事实写入长期记忆。"""
        self.short.add(user_text, assistant_text)
        for fact in extract_facts_by_rules(user_text):
            self._upsert_fact(fact)

    def _upsert_fact(self, fact: str) -> None:
        """事实去重写入长期记忆（同内容不重复）。"""
        if any(it.content == fact for it in self.long.items):
            return
        self.long.add(fact, tags=["用户偏好"])

    # ---------------- 读取 ----------------
    def system_extra(self, query: str, top_k: int = 2) -> str:
        """组装附加到 System Prompt 的记忆文本：长期召回 + 短期摘要/事实。"""
        parts = []
        hits = self.long.search(query, top_k=top_k)
        if hits:
            parts.append("关于该用户的长期记忆："
                         + "；".join(h["content"] for h in hits))
        short_extra = self.short.system_prompt_extra()
        if short_extra:
            parts.append(short_extra)
        return "\n".join(parts)

    def recent_turns(self) -> list:
        """最近轮次消息（[{role, content}] 时间正序），供上下文组装。"""
        return list(self.short.turns)

    def stats(self) -> dict:
        return {"session": self.session_id,
                "long_items": len(self.long.items),
                **self.short.stats()}


def data_dir() -> Path:
    """记忆/状态等运行数据的落盘目录（自动创建）。"""
    d = _DIR / "data"
    d.mkdir(exist_ok=True)
    return d


if __name__ == "__main__":
    mem = SessionMemory("demo", memory_path=str(data_dir() / "memory_demo.json"))
    mem.add_turn("请记住我叫小明，是后端工程师", "好的小明，我会记住。")
    mem.add_turn("年假有几天？", "入职满 1 年有 5 天年假。")
    print("== 记忆统计 ==")
    for k, v in mem.stats().items():
        print(f"  {k}: {v}")
    print("\n== System 附加记忆（查询：公司年假政策）==")
    print(mem.system_extra("公司年假政策"))
