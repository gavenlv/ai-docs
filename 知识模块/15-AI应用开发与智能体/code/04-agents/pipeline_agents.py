# 知识模块/15-AI应用开发与智能体/code/04-agents/pipeline_agents.py
"""研究 -> 写作 -> 审查 三 Agent 流水线（含问题回改循环）。

前置：pip install langgraph langchain-openai langchain-core
把 sk-xxx 换成你的 Key。
"""
import json
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.graph import END, StateGraph

llm = ChatOpenAI(model="deepseek-chat", api_key="sk-xxx")

MAX_ROUNDS = 3  # 防死循环


class State(TypedDict):
    topic: str
    outline: list      # 研究输出：要点列表
    article: str       # 写作输出
    issues: list       # 审查问题清单
    rounds: int


def research_agent(state):
    """Agent1 研究：输出要点列表（JSON）。"""
    resp = llm.invoke(
        [SystemMessage("你是研究员，输出 3 个要点，JSON 数组"),
         HumanMessage(state["topic"])])
    try:
        outline = json.loads(resp.content)
    except Exception:
        outline = ["要点1", "要点2", "要点3"]
    return {"outline": outline}


def writer_agent(state):
    """Agent2 写作：根据要点写成文章。"""
    resp = llm.invoke(
        [SystemMessage("你是作家，根据要点写成短文"),
         HumanMessage(f"要点：{json.dumps(state['outline'], ensure_ascii=False)}\n"
                      f"现有稿件：{state.get('article', '')}")])
    return {"article": resp.content}


def reviewer_agent(state):
    """Agent3 审查：检查事实/结构/风格，返回问题清单。"""
    resp = llm.invoke(
        [SystemMessage("你是编辑，检查文章问题，输出 JSON 数组，无问题输出[]"),
         HumanMessage(state["article"])])
    try:
        issues = json.loads(resp.content)
    except Exception:
        issues = []
    return {"issues": issues, "rounds": state.get("rounds", 0) + 1}


def route(state):
    # 有问题且未超轮数 -> 回去改；否则结束
    if state["issues"] and state["rounds"] < MAX_ROUNDS:
        return "write"
    return END


# 构建图：研究 -> 写作 -> 审查 ->（有问题）写作 /（通过）结束
graph = StateGraph(State)
graph.add_node("research", research_agent)
graph.add_node("write", writer_agent)
graph.add_node("review", reviewer_agent)
graph.add_edge("research", "write")
graph.add_edge("write", "review")
graph.add_conditional_edges("review", route,
                            {"write": "write", END: END})
app = graph.compile()

if __name__ == "__main__":
    result = app.invoke({"topic": "2025 年 AI Agent 发展趋势"})
    print(f"审查轮数: {result['rounds']}, 问题数: {len(result['issues'])}")
    print("最终文章前 200 字:\n", result["article"][:200])
