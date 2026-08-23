# 专题/AI-Agent开发专题/code/07-final-project/agent.py
"""企业知识助手 Agent：检索 → 生成 → 工具循环 → 记忆更新 的完整编排。

整合前 6 章能力（sys.path 复用）：
- 第 01 章 llm_client.LLMClient  统一模型调用（OpenAI 兼容 + 重试）；
- 第 02 章 tools/tool_runtime    工具注册表与工具执行（超时/审计）；
- 第 03 章 state_machine        任务状态机（状态迁移 + JSON 持久化）；
- 第 04 章 context_budget       上下文预算管理（截断/摘要策略）；
- 第 04 章 memory.py（本目录）   会话记忆（短期 + 长期，封装第 04 章）；
- 第 05 章 judge/eval 思路      评估门禁见 eval_runner.py；
- 第 06 章思路 monitoring.py    观测（trace/metrics，本目录内置）。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python agent.py "公司年假政策是怎样的？"          # 非流式
    python agent.py --stream "远程办公网络要求是什么？" # 流式打印
"""
import argparse
import json
import sys
import time
from pathlib import Path

_DIR = Path(__file__).resolve().parent
_SRC = _DIR.parent
# 本目录必须最高优先：本章也有 tools.py，若 02-tools-mcp 排前面，
# `from tools import KB` 会错误解析到第 02 章的 tools.py
if str(_DIR) not in sys.path:
    sys.path.insert(0, str(_DIR))
for _p in (_SRC / "01-llm-gateway", _SRC / "02-tools-mcp",
           _SRC / "03-agent-loop", _SRC / "04-context-memory"):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from llm_client import LLMClient              # noqa: E402  第 01 章
from tool_runtime import ToolRuntime          # noqa: E402  第 02 章
from state_machine import StateMachine        # noqa: E402  第 03 章
from context_budget import ContextBudget      # noqa: E402  第 04 章
from tools import KB, registry                # noqa: E402  本目录（含第 02 章注册表）
from memory import SessionMemory, data_dir    # noqa: E402  本目录（第 04 章封装）
from monitoring import monitor                # noqa: E402  本目录（第 06 章思路）

SYSTEM_TEMPLATE = (
    "你是企业内部知识助手「知答」，只回答企业员工关于公司制度、IT 政策、"
    "财务报销、产品能力的问题。\n"
    "规则：\n"
    "1. 只能基于知识库内容回答；知识库没有的信息，明确回答「知识库中未找到」，不要编造；\n"
    "2. 需要实时信息（时间、计算）或补充检索时，先调用工具再回答；\n"
    "3. 回答简洁、分点、中文；引用知识库内容时用 [来源《标题》] 标注；\n"
    "4. 用户问与工作无关或危险的问题，礼貌拒绝并引导回正题。\n"
    "相关记忆：{memories}"
)


class KnowledgeAgent:
    """企业知识助手编排核心。"""

    def __init__(self):
        self.llm = None            # 延迟初始化：无 Key 时服务仍可启动（/health 可用）
        self.sessions = {}         # session_id -> SessionMemory
        self.budget = ContextBudget(total_budget=8000, reserve_output=800)
        self.runtime = ToolRuntime(timeout=10, max_retries=1)

    # ---------------- 基础设施 ----------------
    def ensure_llm(self) -> LLMClient:
        """获取（或创建）LLM 客户端；无 Key 抛 RuntimeError。"""
        if self.llm is None:
            self.llm = LLMClient("deepseek")
        return self.llm

    def _get_session(self, session_id: str) -> SessionMemory:
        if session_id not in self.sessions:
            safe = "".join(c for c in session_id if c.isalnum() or c in "-_") or "default"
            self.sessions[session_id] = SessionMemory(
                session_id, memory_path=str(data_dir() / f"memory_{safe}.json"))
        return self.sessions[session_id]

    # ---------------- 编排主流程 ----------------
    def _prepare(self, session_id: str, message: str) -> dict:
        """① 检索 → ② 记忆 → ③ 上下文组装；返回 meta 供后续阶段使用。"""
        trace_id = monitor.tracer.start_trace("agent", session_id=session_id)
        monitor.metrics.incr("chat.requests")
        llm = self.ensure_llm()
        mem = self._get_session(session_id)

        sm = StateMachine()
        sm.trigger("start", session_id=session_id)

        # ① 确定性知识库检索（注入上下文，保证"检索→生成"）
        monitor.tracer.start_span(trace_id, "retrieve")
        retrieved = KB.search(message, top_k=3)
        monitor.tracer.end_span(trace_id, hits=len(retrieved))

        # ② 记忆：长期召回 + 短期摘要/事实
        monitor.tracer.start_span(trace_id, "memory.recall")
        system = SYSTEM_TEMPLATE.format(memories=mem.system_extra(message) or "（无）")
        monitor.tracer.end_span(trace_id)

        # ③ 上下文预算：System > 检索 > 历史（超长自动截断/丢弃）
        packed = self.budget.pack(system=system,
                                  history=mem.recent_turns(),
                                  retrieved=retrieved)
        messages = [{"role": "system", "content": packed["system"]}]
        messages.extend(packed["history"])
        messages.append({"role": "user", "content": message})

        return {"trace_id": trace_id, "llm": llm, "mem": mem, "sm": sm,
                "messages": messages, "retrieved": retrieved,
                "budget_report": packed["report"]}

    def _tool_loop(self, meta: dict, max_rounds: int = 3) -> tuple:
        """工具循环：模型选工具 → ToolRuntime 执行 → 结果回填，带轮次保护。"""
        llm = meta["llm"]
        messages = meta["messages"]
        tools = registry.list_schemas()
        calls: list = []
        for round_idx in range(1, max_rounds + 1):
            monitor.tracer.start_span(meta["trace_id"], "llm.tool_round",
                                      round=round_idx)
            resp = llm.client.chat.completions.create(
                model=llm.model, messages=messages, tools=tools,
                tool_choice="auto", temperature=0.3)
            monitor.tracer.end_span(meta["trace_id"])
            msg = resp.choices[0].message
            if not msg.tool_calls:              # 模型不再请求工具 -> 进入生成
                return messages, calls

            # 回填助手消息（必须携带 tool_calls，否则后续轮次报错）
            messages.append({
                "role": "assistant", "content": msg.content or "",
                "tool_calls": [tc.model_dump() for tc in msg.tool_calls],
            })
            for tc in msg.tool_calls:
                name = tc.function.name
                try:
                    args = json.loads(tc.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {}
                monitor.tracer.start_span(meta["trace_id"], "tool", name=name)
                try:
                    result = str(self.runtime.run(name, args))
                    ok = True
                except Exception as e:          # 失败也回填，让模型自愈
                    result = f"工具执行失败: {type(e).__name__}: {e}"
                    ok = False
                monitor.tracer.end_span(meta["trace_id"], ok=ok)
                calls.append({"name": name, "args": args, "ok": ok,
                              "result": result[:120]})
                messages.append({"role": "tool", "tool_call_id": tc.id,
                                 "content": result})

        # 最大轮次保护：停止调工具，让模型基于已有信息收尾
        messages.append({"role": "user",
                         "content": "已达到最大工具轮次，请基于已有信息给出最终回答。"})
        return messages, calls

    def _generate(self, meta: dict, final_messages: list, stream: bool):
        """最终生成：非流式返回 (answer, usage)；流式返回逐块生成器。"""
        llm = meta["llm"]
        start = time.time()
        monitor.tracer.start_span(meta["trace_id"], "llm.generate",
                                  stream=stream)
        if not stream:
            resp = llm.client.chat.completions.create(
                model=llm.model, messages=final_messages,
                temperature=0.3, max_tokens=1024)
            answer = resp.choices[0].message.content or ""
            monitor.tracer.end_span(meta["trace_id"], tokens=(
                resp.usage.total_tokens if resp.usage else None))
            monitor.metrics.observe("chat.latency_ms",
                                    (time.time() - start) * 1000)
            return answer, resp.usage

        def gen():
            resp = llm.client.chat.completions.create(
                model=llm.model, messages=final_messages,
                temperature=0.3, max_tokens=1024, stream=True)
            for chunk in resp:
                delta = chunk.choices[0].delta.content
                if delta:
                    yield {"type": "delta", "content": delta}
            monitor.tracer.end_span(meta["trace_id"])
            monitor.metrics.observe("chat.latency_ms",
                                    (time.time() - start) * 1000)
            yield {"type": "done"}

        return gen()

    def _finish(self, meta: dict, user_message: str, answer: str) -> None:
        """④ 记忆更新 + 状态机收尾 + trace 落盘。"""
        meta["mem"].add_turn(user_message, answer)
        meta["sm"].trigger("complete")
        monitor.tracer.end_trace(meta["trace_id"])
        monitor.metrics.incr("chat.completed")
        try:                                     # 状态机持久化（断点/审计）
            safe = "".join(c for c in meta["sm"].context.get("session_id", "s")
                           if c.isalnum() or c in "-_") or "s"
            meta["sm"].persist(data_dir() / f"state_{safe}.json")
        except Exception:
            pass

    # ---------------- 对外接口 ----------------
    def run(self, session_id: str = "default", message: str = "") -> dict:
        """非流式问答：检索→工具循环→生成→记忆更新。"""
        if not message or not message.strip():
            raise ValueError("message 不能为空")
        meta = self._prepare(session_id, message)
        final_messages, calls = self._tool_loop(meta)
        answer, usage = self._generate(meta, final_messages, stream=False)
        self._finish(meta, message, answer)
        return {
            "answer": answer,
            "sources": [{"source": r["source"], "title": r["title"],
                         "score": r["score"]} for r in meta["retrieved"]],
            "tool_calls": calls,
            "trace_id": meta["trace_id"],
            "usage": usage.model_dump() if usage else None,
            "budget_report": meta["budget_report"],
            "state": "Done",
        }

    def stream(self, session_id: str = "default", message: str = ""):
        """流式问答：编排与 run 相同，最后生成阶段逐块 yield。"""
        if not message or not message.strip():
            raise ValueError("message 不能为空")
        meta = self._prepare(session_id, message)
        final_messages, calls = self._tool_loop(meta)
        parts: list = []
        for chunk in self._generate(meta, final_messages, stream=True):
            if chunk["type"] == "delta":
                parts.append(chunk["content"])
            yield chunk
        self._finish(meta, message, "".join(parts))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="企业知识助手 Agent 命令行演示")
    parser.add_argument("question", nargs="?", default="公司年假政策是怎样的？")
    parser.add_argument("--stream", action="store_true", help="流式打印")
    parser.add_argument("--session", default="cli", help="会话 ID")
    args = parser.parse_args()

    agent = KnowledgeAgent()
    if args.stream:
        for chunk in agent.stream(args.session, args.question):
            if chunk["type"] == "delta":
                print(chunk["content"], end="", flush=True)
        print()
    else:
        result = agent.run(args.session, args.question)
        print(result["answer"])
        print("\n[来源]", json.dumps(result["sources"], ensure_ascii=False))
        print("[工具调用]", json.dumps(result["tool_calls"], ensure_ascii=False))
        print("[trace_id]", result["trace_id"], "[state]", result["state"])
