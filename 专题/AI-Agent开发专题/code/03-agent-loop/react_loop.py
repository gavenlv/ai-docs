# 专题/AI-Agent开发专题/code/03-agent-loop/react_loop.py
"""最小 ReAct Agent Loop：Thought → Action → Observation → 更新状态。

复用第 01 章 code/01-llm-gateway/llm_client.py 的 LLMClient；
工具为目录内最小实现（calculator 安全四则运算 + search_docs 本地知识检索）。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python react_loop.py "计算 (3+5)*2，然后查一下 DeepSeek 的 base_url"
    python react_loop.py "1+2*3 等于多少" --max-steps 3
"""
import ast
import json
import operator
import sys
from pathlib import Path

# 复用第 01 章 llm_client（同仓库内，路径相对稳定）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))
from llm_client import LLMClient  # noqa: E402

# ---------------------------------------------------------------- 工具定义

# 内置文档库（模拟企业知识库，避免依赖外部检索服务）
_DOCS = {
    "deepseek": "DeepSeek 的 OpenAI 兼容接口 base_url 为 https://api.deepseek.com，"
                "对话模型名为 deepseek-chat，API Key 从环境变量 DEEPSEEK_API_KEY 读取。",
    "react": "ReAct 范式循环四步：Thought（推理）→ Action（行动）→ Observation（观察）"
             "→ 更新状态，直到任务完成或达到最大轮次。",
    "mcp": "MCP（Model Context Protocol）是统一的工具接入协议：Server 暴露工具，"
           "Client 调用工具，一次接入多处复用。",
    "状态机": "状态机由状态、事件、迁移函数组成，让长任务可暂停、可恢复、崩溃可重建。",
    "interrupt": "人工接管（interrupt）：在关键节点（如发邮件、扣款）执行前暂停，"
                 "等待人工确认后才继续，是 Agent 安全性的最后一道闸。",
}

TOOLS = [
    {
        "name": "calculator",
        "description": "计算四则运算数学表达式，例如 1+2*3、((3+5)*2)/4",
        "parameters": {
            "type": "object",
            "properties": {"expression": {"type": "string", "description": "数学表达式"}},
            "required": ["expression"],
        },
    },
    {
        "name": "search_docs",
        "description": "在本地知识库中按关键词检索资料片段，关键词如 deepseek / react / mcp",
        "parameters": {
            "type": "object",
            "properties": {"keyword": {"type": "string", "description": "检索关键词"}},
            "required": ["keyword"],
        },
    },
]

# 安全四则运算求值（只允许白名单算子，禁止任意代码执行）
_ALLOWED_BINOPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_ALLOWED_UNARYOPS = {ast.USub: operator.neg, ast.UAdd: operator.pos}


def safe_eval(expr: str) -> float:
    """用 AST 白名单方式求值四则运算，避免 eval 的任意代码执行风险。"""
    tree = ast.parse(expr, mode="eval")

    def _eval(node):
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_BINOPS:
            return _ALLOWED_BINOPS[type(node.op)](_eval(node.left), _eval(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_UNARYOPS:
            return _ALLOWED_UNARYOPS[type(node.op)](_eval(node.operand))
        raise ValueError(f"不支持的表达式语法: {type(node).__name__}")

    return _eval(tree)


def run_tool(name: str, args: dict) -> str:
    """执行工具并返回可读的 observation 文本。"""
    if name == "calculator":
        expr = str(args.get("expression", "")).strip()
        try:
            return f"计算结果: {safe_eval(expr)}"
        except Exception as e:
            return f"计算失败: {e}"
    if name == "search_docs":
        keyword = str(args.get("keyword", "")).strip().lower()
        hits = []
        for key, text in _DOCS.items():
            if keyword in key.lower():
                hits.append((1.0, text))
            elif keyword in text.lower():
                hits.append((0.5, text))
        if not hits:
            return f"未找到与「{keyword}」相关的资料"
        hits.sort(reverse=True)
        return "找到资料:\n" + "\n".join(f"- {text}" for _, text in hits[:2])
    return f"未知工具: {name}"


# ---------------------------------------------------------------- ReAct 主循环

SYSTEM_PROMPT = """你是一个 ReAct Agent。你只能输出一个 JSON 对象，不要输出任何其他内容。

JSON 结构：
{{"thought": "你这一步的推理", "action": "工具名或 finish", "action_input": {{...}}}}

可用动作：{tool_names}；当任务完成时 action 必须为 "finish"，
此时 action_input 为 {{"answer": "最终答案"}}。

规则：
1. 先写 thought 推理，再选 action，一次只执行一步；
2. 工具执行结果会以 observation 追加在对话里，基于它继续推理；
3. 不要重复调用已得到相同结果的工具；拿不到结果就明确用 finish 给出已知结论；
4. 任务完成必须用 finish 收尾。
"""


def _parse_step(content: str):
    """解析模型输出为 (thought, action, action_input)；失败返回 (None, None, None)。"""
    try:
        data = json.loads(content)
        if not isinstance(data, dict):
            return None, None, None
        action = str(data.get("action", "")).strip()
        known = {t["name"] for t in TOOLS} | {"finish"}
        if action not in known:
            return None, None, None
        args = data.get("action_input") or {}
        if not isinstance(args, dict):
            args = {}
        return data.get("thought"), action, args
    except (json.JSONDecodeError, AttributeError):
        return None, None, None


def react_loop(llm: LLMClient, task: str, max_steps: int = 5) -> str:
    """ReAct 主循环：Thought → Action → Observation → 更新状态，直到 finish。

    带两层保护：最大轮次上限 + 连续重复动作检测（防死循环）。
    """
    tool_desc = "\n".join(
        f"- {t['name']}: {t['description']}（参数 {json.dumps(t['parameters'], ensure_ascii=False)}）"
        for t in TOOLS
    )
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            tool_names="、".join(t["name"] for t in TOOLS) + "、finish")},
        {"role": "user", "content": f"任务：{task}\n\n可用工具说明：\n{tool_desc}"},
    ]

    repeat_guard = []   # 最近 3 步的 (action, action_input) 指纹，防死循环
    for step in range(1, max_steps + 1):
        print(f"\n===== 第 {step}/{max_steps} 步 =====")
        content = llm.chat(messages, temperature=0,
                           response_format={"type": "json_object"},
                           max_tokens=512)
        thought, action, args = _parse_step(content)
        if action is None:
            note = f"模型输出无法解析为合法动作，原始输出：{content[:200]}"
            print(f"[解析失败] {note}")
            messages.append({"role": "assistant", "content": content})
            messages.append({"role": "user", "content": f"Observation: {note}"})
            continue

        print(f"Thought: {thought}")
        print(f"Action: {action}  {json.dumps(args, ensure_ascii=False)}")

        if action == "finish":
            return str(args.get("answer", ""))

        # 死循环保护：同一工具同一入参连续出现 3 次即视为原地打转
        fingerprint = (action, json.dumps(args, sort_keys=True))
        repeat_guard.append(fingerprint)
        if len(repeat_guard) >= 3 and repeat_guard[-1] == repeat_guard[-2] == repeat_guard[-3]:
            raise RuntimeError(f"检测到死循环：连续 3 步重复调用 {action} {args}，已强制终止")

        observation = run_tool(action, args)
        print(f"Observation: {observation}")
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": f"Observation: {observation}"})

    raise RuntimeError(f"达到最大轮次 {max_steps} 仍未完成，已强制终止（防止无限烧钱）")


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "计算 (3+5)*2，然后用 search_docs 查一下 deepseek 的 base_url 是多少"
    max_steps = 5
    if "--max-steps" in sys.argv:
        max_steps = int(sys.argv[sys.argv.index("--max-steps") + 1])

    llm = LLMClient("deepseek")   # 复用第 01 章封装：超时 + 退避重试
    try:
        answer = react_loop(llm, task, max_steps=max_steps)
        print(f"\n===== 最终答案 =====\n{answer}")
    except RuntimeError as e:
        print(f"\n[循环终止] {e}")
