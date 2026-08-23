# 知识模块/15-AI应用开发与智能体/code/04-agents/research_agent.py
"""研究助手：草稿 -> 人工确认(interrupt) -> 修改 -> 确认 的 LangGraph 示例。

前置：pip install langgraph langchain-openai langchain-core
把 sk-xxx 换成你的 Key。
"""
from typing import TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint import MemorySaver
from langgraph.graph import END, StateGraph
from langgraph.types import interrupt


class AgentState(TypedDict):
    messages: list
    draft: str
    approved: bool
    feedback: str


llm = ChatOpenAI(model="deepseek-chat", api_key="sk-xxx")


def draft_node(state):
    """草稿节点：生成回答草稿。"""
    resp = llm.invoke(state["messages"])
    return {"draft": resp.content}


def review_node(state):
    """人工确认节点：interrupt 挂起，等待外部确认/反馈。"""
    decision = interrupt({"draft": state["draft"]})
    return {"approved": decision.get("approved", False),
            "feedback": decision.get("feedback", "")}


def revise_node(state):
    """修改节点：按反馈修正草稿。"""
    messages = state["messages"] + [
        HumanMessage(f"按反馈修改草稿：\n{state['draft']}\n反馈：{state['feedback']}")]
    resp = llm.invoke(messages)
    return {"draft": resp.content}


def route(state):
    return "revise" if not state["approved"] else END


# 构建图：草稿 -> 人工确认 ->（不通过）修改 -> 再确认 /（通过）结束
graph = StateGraph(AgentState)
graph.add_node("draft", draft_node)
graph.add_node("review", review_node)
graph.add_node("revise", revise_node)
graph.set_entry_point("draft")
graph.add_edge("draft", "review")
graph.add_conditional_edges("review", route, {"revise": "revise", END: END})
graph.add_edge("revise", "review")
app = graph.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    config = {"configurable": {"thread_id": "task-1"}}
    # 第一步：生成草稿（停在 review 节点等待审批）
    app.invoke(
        {"messages": [SystemMessage("你是研究助手"),
                      HumanMessage("总结 2024 年大模型趋势")]},
        config)
    # 第二步：外部人工给出确认/反馈（恢复执行）
    result = app.invoke({"approved": False, "feedback": "补充成本部分"}, config)
    print("最终草稿:", result.get("draft", "")[:200])
