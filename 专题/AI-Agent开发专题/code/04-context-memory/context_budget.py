# 专题/AI-Agent开发专题/code/04-context-memory/context_budget.py
"""上下文预算管理：token 估算 + 优先级截断 / 摘要策略。

类比：上下文窗口是一张固定大小的"办公桌"——
- System   = 岗位说明书（必须放在桌上）
- 检索片段  = 参考资料（只放最有用的几张）
- 历史     = 聊天记录（放最近的，更早的记成摘要）
- 输出     = 待写的回信（必须预留空位）

优先级：System > 检索片段 > 历史 > 输出预留。
超长时的处理策略：① 检索片段按相关度从高到低装，装不下的丢弃；
② 历史保留"最近优先"，超长丢弃最旧的；③ System 超长时保留头尾。

用法：
    budget = ContextBudget(total_budget=8000)
    result = budget.pack(system=sys_text, history=history, retrieved=retrieved)
    print(result["report"])      # 各区块 token 占用报告
"""
import re
from typing import Dict, List, Optional


def estimate_tokens(text: str) -> int:
    """粗略估算 token 数：中文 1 字 ≈ 1.5 token，英文 1 词 ≈ 1.3 token。

    只用于预算分配，不追求精确（精确估算需分词器，如 tiktoken；
    生产环境可把本函数替换成 tiktoken 或模型自带 tokenizer）。
    """
    if not text:
        return 0
    zh_chars = re.findall(r"[\u4e00-\u9fff]", text)
    en_tokens = re.findall(r"[A-Za-z0-9_]+", text)
    en_len = sum(len(w) for w in en_tokens)
    other = len(text) - len(zh_chars) - en_len
    return int(len(zh_chars) * 1.5 + len(en_tokens) * 1.3 + other * 0.4)


class ContextBudget:
    """按优先级给上下文各区块分配 token 预算，超长自动截断/丢弃。"""

    def __init__(self, total_budget: int = 8000,
                 reserve_system: int = 600, reserve_output: int = 800):
        self.total_budget = total_budget      # 模型上下文窗口上限
        self.reserve_system = reserve_system  # System Prompt 预留额度
        self.reserve_output = reserve_output  # 输出预留额度

    # ---------- 各区块的裁剪策略 ----------
    def fit_system(self, system: str) -> str:
        """System 永远保留；超长时保留开头（角色规则）与结尾（输出格式要求）。"""
        if estimate_tokens(system) <= self.reserve_system:
            return system
        max_chars = max(1, int(self.reserve_system / 1.5))  # 按中文 1 字≈1.5 token 折算
        half = max_chars // 2
        return system[:half] + "\n...(中略)...\n" + system[-half:]

    def fit_retrieved(self, retrieved: List[dict], max_tokens: int) -> List[dict]:
        """检索片段按分数从高到低装，装不下的丢弃。"""
        picked: List[dict] = []
        used = 0
        for item in sorted(retrieved, key=lambda x: x.get("score", 0), reverse=True):
            t = estimate_tokens(item["content"])
            if used + t > max_tokens and picked:
                break
            picked.append(item)
            used += t
        return picked

    def fit_history(self, history: List[dict], max_tokens: int) -> List[dict]:
        """历史保留"最近优先"，从新到旧装，超长丢弃最旧的；保持时间正序返回。"""
        picked: List[dict] = []
        used = 0
        for msg in reversed(history):
            t = estimate_tokens(msg["content"])
            if used + t > max_tokens and picked:
                break
            picked.append(msg)
            used += t
        return list(reversed(picked))

    # ---------- 总装入口 ----------
    def pack(self, system: str = "", history: Optional[List[dict]] = None,
             retrieved: Optional[List[dict]] = None,
             max_output: Optional[int] = None) -> dict:
        """把各区块装进上下文窗口，返回最终内容与预算报告。

        history:   [{"role", "content"}] 按时间正序
        retrieved: [{"content", "score"}] 任意顺序（内部按分数排序）
        """
        history = history or []
        retrieved = retrieved or []
        max_output = max_output or self.reserve_output
        middle = self.total_budget - self.reserve_system - max_output

        sys_text = self.fit_system(system)
        ret = self.fit_retrieved(retrieved, max_tokens=int(middle * 0.5))
        his = self.fit_history(history, max_tokens=int(middle * 0.5))

        report = {
            "total_budget": self.total_budget,
            "system": estimate_tokens(sys_text),
            "retrieved": sum(estimate_tokens(i["content"]) for i in ret),
            "history": sum(estimate_tokens(m["content"]) for m in his),
            "output_reserved": max_output,
            "dropped_retrieved": len(retrieved) - len(ret),
            "dropped_history": len(history) - len(his),
        }
        return {"system": sys_text, "history": his,
                "retrieved": ret, "report": report}


def summarize_text(text: str, max_sentences: int = 4) -> str:
    """无 LLM 的兜底摘要：保留首尾句 + 中略提示。

    生产环境应替换为 LLM 摘要（见 short_term_memory.py 的 summarize_with_llm），
    这里保证"没有 Key 也能演示预算管理的摘要策略"。
    """
    sentences = [s for s in re.split(r"(?<=[。！？.!?])", text.strip()) if s.strip()]
    if not sentences:
        return ""
    if len(sentences) <= max_sentences:
        return text.strip()
    head = "".join(sentences[:2])
    tail = "".join(sentences[-2:])
    return f"{head}……（省略 {len(sentences) - max_sentences} 句）……{tail}"


if __name__ == "__main__":
    # 演示：模拟一个 4000 token 窗口，System 超长、历史 20 轮、检索 10 条
    budget = ContextBudget(total_budget=4000)

    system = ("你是一位资深后端工程师，负责回答项目部署、性能优化、代码评审问题。"
              "回答要求：先给结论，再给理由；涉及代码必须给出完整可运行示例；"
              "不确定的信息必须明确说明，禁止编造。") * 30  # 故意超长

    history = [
        {"role": "user" if i % 2 == 0 else "assistant",
         "content": f"第{i}轮对话内容：讨论 Docker 镜像构建、Nginx 反向代理配置、"
                    f"Gunicorn 工作进程数调优、Redis 缓存策略等话题……"}
        for i in range(20)
    ]

    retrieved = [
        {"content": f"检索片段{i}：FastAPI 流式响应 StreamingResponse 与中间件实现细节，"
                    f"涉及 SSE 协议、异步生成器、断连处理等。",
         "score": 1.0 - i * 0.08}
        for i in range(10)
    ]

    result = budget.pack(system=system, history=history, retrieved=retrieved)
    report = result["report"]
    print("== 上下文预算报告 ==")
    for k, v in report.items():
        print(f"{k}: {v}")
    print(f"\n进入窗口的历史轮数：{len(result['history'])} / {len(history)}")
    print(f"进入窗口的检索条数：{len(result['retrieved'])} / {len(retrieved)}")
    print("\n== 摘要策略示例 ==")
    long_text = ("第一句：今天我们讨论了上下文窗口管理。第二句：结论是优先保证 System。"
                 "第三句：检索片段按相关度排序。第四句：历史保留最近。"
                 "第五句：超长时用摘要兜底。第六句：摘要会丢失细节。第七句：所以要控制摘要粒度。")
    print(summarize_text(long_text))