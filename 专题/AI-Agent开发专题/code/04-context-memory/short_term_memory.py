# 专题/AI-Agent开发专题/code/04-context-memory/short_term_memory.py
"""短期记忆（会话级）：滚动窗口 + 滚动摘要 + 关键事实抽取。

解决的问题：上下文装不下全部对话历史时，怎么保留
"最近细节 + 早期脉络 + 用户偏好/约束"。

三段式策略：
1. 最近 N 轮：原样保留（细节最新鲜，模型直接可用）；
2. 更早的轮次：逐段压缩成滚动摘要（保留事件脉络）；
3. 全局：抽取关键事实（用户偏好、约束、实体、已确认决定），始终携带。

关键事实抽取两种实现：
- extract_facts_by_rules：正则规则版，零依赖、开箱即用（默认）；
- extract_facts_with_llm：LLM 版，更准，需要 DEEPSEEK_API_KEY。
滚动摘要默认走 LLM（use_llm=True），没有 Key 时自动降级为规则版。

用法：
    mem = ShortTermMemory(max_turns=3, use_llm=False)
    mem.add("用户话", "助手话")
    print(mem.system_prompt_extra())     # 附加到 System 的记忆文本
"""
import os
import re
from typing import List

from openai import OpenAI

from context_budget import estimate_tokens  # 复用 token 估算（同目录模块）


def _get_client() -> OpenAI:
    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("缺少环境变量 DEEPSEEK_API_KEY")
    return OpenAI(api_key=api_key, base_url="https://api.deepseek.com")


# ---------- 关键事实抽取：规则版 ----------
_PREFERENCE_PATTERNS = [
    r"(?:我|用户)(?:喜欢|不喜欢|偏爱|讨厌|希望|要求|坚持|习惯|需要)[^，。；,;]{2,30}",
    r"(?:记住|注意|以后|下次)[^，。；,;]{2,30}",
    r"(?:我叫|我是|我的名字是|我的职业是|我在)[^，。；,;]{2,30}",
    r"(?:必须|禁止|千万别|一定不要|无论如何)[^，。；,;]{2,30}",
]


def extract_facts_by_rules(text: str) -> List[str]:
    """用正则抽取"用户偏好/约束/身份"类事实，零依赖。"""
    facts: List[str] = []
    for pat in _PREFERENCE_PATTERNS:
        for m in re.finditer(pat, text):
            fact = m.group(0).strip()
            if len(fact) >= 4 and fact not in facts:
                facts.append(fact)
    return facts[:10]


def extract_facts_with_llm(dialog_text: str) -> List[str]:
    """LLM 版关键事实抽取：更准，能理解上下文隐含偏好。"""
    client = _get_client()
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system",
             "content": "你是记忆抽取器。从对话中抽取需要长期记住的关键事实"
                        "（用户偏好、约束、重要实体、已确认的决定），每条一行，"
                        "不要编号、不要解释；没有则输出'无'。"},
            {"role": "user", "content": dialog_text},
        ],
        temperature=0,
    )
    content = resp.choices[0].message.content or ""
    facts = [ln.strip().lstrip("-•") for ln in content.splitlines()
             if ln.strip() and ln.strip() != "无"]
    return facts[:10]


# ---------- 滚动摘要 ----------
def summarize_with_llm(dialog_text: str, max_tokens: int = 200) -> str:
    """LLM 滚动摘要：把一段对话压缩成一句话级别的脉络。"""
    client = _get_client()
    resp = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system",
             "content": "把下面的对话历史压缩成 150 字以内的摘要，"
                        "保留事件脉络、关键结论与待办事项，不要解释。"},
            {"role": "user", "content": dialog_text},
        ],
        temperature=0.2,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or "").strip()


class ShortTermMemory:
    """会话级短期记忆：滚动窗口 + 摘要 + 关键事实。"""

    def __init__(self, max_turns: int = 6, use_llm: bool = False):
        self.max_turns = max_turns        # 窗口内保留的"回合数"（1 回合 = 一问一答）
        self.use_llm = use_llm            # True 时摘要/事实走 LLM，失败自动降级规则
        self.turns: List[dict] = []       # 最近轮次，按时间正序
        self.summary: str = ""            # 早期历史的滚动摘要
        self.facts: List[str] = []        # 全局关键事实

    # ---------- 写入 ----------
    def add(self, user_text: str, assistant_text: str) -> None:
        """追加一问一答；超过窗口后把最旧的回合滚进摘要与事实。"""
        self.turns.append({"role": "user", "content": user_text})
        self.turns.append({"role": "assistant", "content": assistant_text})
        self._rollup_if_needed()

    def _rollup_if_needed(self) -> None:
        """把最旧的若干回合压缩：事实抽取 + 摘要滚动。"""
        while len(self.turns) > self.max_turns * 2:
            oldest = self.turns[:2]
            del self.turns[:2]
            dialog = "\n".join(f"{m['role']}: {m['content']}" for m in oldest)
            # 1) 关键事实（规则版永远可用；LLM 版失败自动降级）
            for fact in extract_facts_by_rules(dialog):
                if fact not in self.facts:
                    self.facts.append(fact)
            if self.use_llm:
                try:
                    self.summary += summarize_with_llm(dialog) + "；"
                    continue
                except RuntimeError:
                    self.use_llm = False  # 无 Key，降级为规则版
            # 2) 规则版滚动摘要：问→答 摘要
            q = oldest[0]["content"]
            a = oldest[1]["content"]
            self.summary += f"「{q[:40]}」→「{a[:40]}」。"

    # ---------- 读取 ----------
    def system_prompt_extra(self) -> str:
        """返回附加到 System Prompt 的记忆文本（摘要 + 关键事实）。"""
        parts = []
        if self.summary:
            parts.append(f"早期对话摘要：{self.summary}")
        if self.facts:
            parts.append("关键事实：" + "；".join(dict.fromkeys(self.facts)))
        return "\n".join(parts)

    def build_context(self) -> str:
        """组装完整上下文文本：摘要 + 事实 + 最近轮次（可注入首条 user 消息）。"""
        parts = []
        extra = self.system_prompt_extra()
        if extra:
            parts.append(extra)
        if self.turns:
            parts.append("最近对话：")
            parts.extend(f"{m['role']}: {m['content']}" for m in self.turns)
        return "\n".join(parts)

    def stats(self) -> dict:
        """记忆统计：当前窗口轮数、摘要长度、事实条数。"""
        return {
            "window_turns": len(self.turns) // 2,
            "summary_tokens": estimate_tokens(self.summary),
            "facts": len(self.facts),
        }


if __name__ == "__main__":
    mem = ShortTermMemory(max_turns=2, use_llm=False)  # 窗口小，便于观察滚动

    dialogs = [
        ("我叫小明，是一名后端开发工程师，正在做项目 alpha。",
         "好的小明，项目 alpha 的部署方案我会重点关注。"),
        ("部署我偏好用 Docker，不喜欢手动登录服务器操作。",
         "明白，后续方案默认给 Docker Compose。"),
        ("数据库连接串千万不要写进代码里。",
         "收到，Key 一律走环境变量，这是安全铁律。"),
        ("帮我把 Nginx 配置优化一下，之前并发一高就 502。",
         "建议调整 worker_processes 与 keepalive 参数。"),
        ("记住了，以后上线前必须先跑一遍压测。",
         "好的，发布门禁里会加入压测环节。"),
    ]
    for u, a in dialogs:
        mem.add(u, a)

    print("== 记忆统计 ==")
    for k, v in mem.stats().items():
        print(f"{k}: {v}")
    print("\n== 附加到 System 的记忆文本 ==")
    print(mem.system_prompt_extra())
