# 第 03 章 · Agent Loop、状态机与 Codebase Agent

> **本章目标**：让 Agent 从"单轮问答"升级为"可自主规划、多步执行、可中断恢复"的工作流，并落地一个代码库 Agent。
> **本章产出**：一个基于状态机的可恢复 Agent（支持中断、人工接管、断点续跑）+ Codebase Agent。
> **前置要求**：本专题自包含；建议先完成第 01 章（llm_client / Gateway）与第 02 章（工具调用）；具备 Python 基础。
> **预计时长**：3~5 天
> **配套代码**：`code/03-agent-loop/`

---

## 1. 概念解析

### 1.1 为什么 Agent 需要"循环 + 状态"

第 01 章解决了"稳定调模型"，第 02 章让模型"能调用工具"。但真正的 Agent 与"调一次接口"有本质区别：

| 维度 | 单轮问答 | Agent 任务 |
|------|---------|-----------|
| 次数 | 一次模型调用 | 多轮模型调用（可能 5~20 轮） |
| 决策 | 一次给定全部上下文 | 每轮根据上一步结果再决策（**循环**） |
| 进度 | 无 | 必须记住"做到哪一步了"（**状态**） |
| 失败 | 报错重试 | 可能死循环、越绕越远、中途需要人介入 |

**核心洞察**：Agent 的本质是"**思考 → 行动 → 观察 → 再思考**"的循环，循环必须带**终止条件**；多步之间必须能**保存/恢复进度**。这两件事就是本章的 Agent Loop 与状态机。

**类比**：单轮问答像"回答一道题"，Agent 像"做一个项目"——做项目要列计划、执行、检查结果、根据结果调整，还要能中途暂停（等审批）、崩溃了能从断点继续。

### 1.2 ReAct 范式：Thought → Action → Observation

ReAct（Reasoning + Acting）是目前最主流的 Agent 循环范式，四步一循环：

1. **Thought（推理）**：基于当前信息，想清楚这一步该做什么；
2. **Action（行动）**：调用一个工具（或直接给出答案）；
3. **Observation（观察）**：拿到工具执行结果；
4. **更新状态**：把结果写回对话/上下文，进入下一轮。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Agent(循环)
    participant L as LLM
    participant T as 工具
    U->>A: 任务
    loop ReAct 循环（最多 N 轮，超限强制终止）
        A->>L: Thought + Action(JSON)
        L-->>A: 工具调用意图
        A->>T: 执行工具（超时/异常处理）
        T-->>A: Observation
        Note over A: 更新状态 → 继续或终止
    end
    A-->>U: 最终答案
```

| 概念 | 说明 | 工程要点 |
|------|------|---------|
| **Thought** | 模型对当前处境的推理 | 用结构化输出让 Thought 可解析（JSON） |
| **Action** | 选一个工具或 `finish` | 工具名 + 参数必须严格符合 Schema |
| **Observation** | 工具执行结果 | 结果**必须截断**（超长会撑爆上下文、烧钱） |
| **更新状态** | 把结果写回对话历史 | 历史也会膨胀，需要窗口管理（第 04 章） |
| **终止条件** | 完成任务 / 达到最大轮次 / 模型放弃 / 安全触发 | **必须至少有"最大轮次"兜底**，否则可能无限循环烧钱 |

**失败模式（本章避坑重点）**：
- **死循环**：模型反复调用同一工具拿不到新信息；
- **重复调用**：同一工具同一入参调了 N 遍（应缓存结果）；
- **越绕越远**：每个 action 都"成功"但永远不 finish——所以要有轮次上限 + 重复动作检测。

### 1.3 状态机：让长任务可暂停、可恢复

自由写 `while` 循环也能做 Agent，但遇到这些需求就失控了：

- 任务跑一半，**人工审批**要等 2 小时——循环挂起？内存里的进度怎么办？
- **进程崩溃**，进度全丢，只能从头跑；
- 代码里到处是 `if` 判断"现在该干嘛"，改一处坏三处。

**状态机（State Machine）**把"现在处于什么阶段、什么事件能导致什么迁移"显式建模：

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Running: start
    Running --> Running: step
    Running --> Waiting: wait
    Running --> Interrupted: interrupt
    Running --> Done: complete
    Running --> Error: fail
    Waiting --> Running: resume
    Waiting --> Interrupted: interrupt
    Interrupted --> Running: resume
    Interrupted --> Idle: cancel
    Error --> Running: retry
    Error --> Idle: reset
    Done --> Idle: reset
    Done --> [*]
    Error --> [*]
```

| 概念 | 说明 | 工程要点 |
|------|------|---------|
| **状态（State）** | Agent 所处阶段：`Idle / Running / Waiting / Interrupted / Done / Error` | 状态集合尽量小、语义互斥 |
| **事件（Event）** | 触发迁移的动作：`start / step / interrupt / resume / complete ...` | 事件 = 外界唯一能"推动"状态机的方式 |
| **迁移（Transition）** | 合法迁移表 `(状态, 事件) -> 新状态` | **非法迁移必须报错**，宁可失败也不静默跳状态 |
| **持久化（Persist）** | 状态 + 上下文序列化（JSON/Redis/PG） | 落盘后才算"可恢复"，见 3.2 |

**为什么状态机适合 Agent**：长任务 = 状态机里一次多步迁移；人工接管 = `interrupt` 事件切到 `Interrupted`；崩溃恢复 = 从持久化状态重建后 `resume`。这让"暂停/恢复/人工介入"从"靠程序员记"变成"数据结构的必然"。

### 1.4 interrupt 人工接管

**为什么需要**：Agent 一旦自主执行**不可逆 / 高风险**操作（发邮件、扣款、删除数据、改生产代码），出错代价极高。所以关键节点执行前必须**暂停**，把控制权交还人工。

两种落地方式（3.3 两种都演示）：

| 方式 | 做法 | 适用 |
|------|------|------|
| 节点内确认 | 工具函数内部 `input()` / 回调询问，确认才继续 | 流程简单、单机演示 |
| 异常中断 + 状态机 | 抛 `InterruptError` → 上层把状态切到 `Interrupted` → 人工决策后 `resume` / `cancel` | 长任务、需断点续跑、多节点编排 |

**设计要点**：interrupt 必须放在**真正执行副作用之前**（如"发送前"而不是"发送后"）；人工决策要**持久化**（审批记录），且支持"超时默认拒绝/超时提醒"。

### 1.5 Codebase Agent：代码感知 + 安全修改

普通问答 Agent 面向文档；**Codebase Agent** 面向代码库，多了两个硬需求：

1. **代码感知**：要能回答"这个函数在哪、干什么、被谁调用"——需要**索引 + 检索**（文件→按函数/类切块→符号/关键词匹配，向量检索见第 04 章）；
2. **安全修改**：改代码是高风险动作，必须**读多写少**：默认只读检索问答；要修改时走 `diff 预览 → 人工确认 → 才写盘`。

| 能力 | 普通问答 Agent | Codebase Agent |
|------|---------------|----------------|
| 数据源 | 文档/网页 | 代码文件（符号、结构敏感） |
| 检索粒度 | 段落 | 函数/类级切片 + 符号索引 |
| 修改能力 | 无 | 有，但必须 diff 预览 + 人工确认 |
| 典型任务 | 写文案、总结 | "这个 bug 在哪"、"重构这个函数" |

---

## 2. 准备工作

### 2.1 安装依赖

```powershell
cd "专题/AI-Agent开发专题/code/03-agent-loop"
pip install -r requirements.txt
```

> 依赖仅 `openai`（复用第 01 章 `llm_client.py` 需要）。`state_machine.py` 与 `interrupt_demo.py` 零第三方依赖，可完全离线运行。

### 2.2 设置 API Key（仅 ReAct 循环与 Codebase 问答需要）

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"
```

### 2.3 目录约定

```
code/03-agent-loop/
├── react_loop.py        # 3.1 最小 ReAct 循环
├── state_machine.py     # 3.2 状态机 + 断点恢复
├── interrupt_demo.py    # 3.3 人工接管（发送前确认）
├── codebase_agent.py    # 3.4 Codebase Agent
├── requirements.txt
└── README.md
```

> 说明：`react_loop.py` / `codebase_agent.py` 通过 `sys.path` 复用第 01 章 `code/01-llm-gateway/llm_client.py` 的 `LLMClient`（多厂商 + 超时 + 退避重试），不重复造轮子。

---

## 3. 实操案例

### 3.1 最小 ReAct 循环（react_loop.py）

目标：跑通完整的 ReAct 循环——模型输出 JSON 决策 → 执行工具 → 观察结果回填 → 继续，直到 `finish` 或触发保护。完整代码见 `code/03-agent-loop/react_loop.py`，核心如下：

```python
# code/03-agent-loop/react_loop.py（核心：ReAct 主循环 + 双层保护）
def react_loop(llm: LLMClient, task: str, max_steps: int = 5) -> str:
    """Thought → Action → Observation → 更新状态，直到 finish。"""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT.format(
            tool_names="calculator、search_docs、finish")},
        {"role": "user", "content": f"任务：{task}"},
    ]
    repeat_guard = []   # 最近 3 步 (action, action_input) 指纹，防死循环
    for step in range(1, max_steps + 1):
        content = llm.chat(messages, temperature=0,
                           response_format={"type": "json_object"},
                           max_tokens=512)
        thought, action, args = _parse_step(content)
        print(f"Thought: {thought}")
        print(f"Action: {action}  {json.dumps(args, ensure_ascii=False)}")
        if action == "finish":
            return str(args.get("answer", ""))
        # 死循环保护：同一工具同一入参连续 3 步 → 强制终止
        fingerprint = (action, json.dumps(args, sort_keys=True))
        repeat_guard.append(fingerprint)
        if len(repeat_guard) >= 3 and repeat_guard[-3:] == [fingerprint] * 3:
            raise RuntimeError(f"检测到死循环，已强制终止")
        observation = run_tool(action, args)      # 执行工具（见 run_tool）
        print(f"Observation: {observation}")
        messages.append({"role": "assistant", "content": content})
        messages.append({"role": "user", "content": f"Observation: {observation}"})
    raise RuntimeError(f"达到最大轮次 {max_steps} 仍未完成，已强制终止")
```

配套 2 个简单工具：`calculator`（**AST 白名单求值**，绝不用裸 `eval`）与 `search_docs`（内置知识库关键词检索）。工具 Schema 与第 02 章同格式，可直接扩展。

**运行**：

```powershell
python react_loop.py "计算 (3+5)*2，然后用 search_docs 查一下 deepseek 的 base_url 是多少"
```

**预期输出**（示例，逐步打印）：

```text
===== 第 1/5 步 =====
Thought: 任务包含两个子问题：先算 (3+5)*2，再查 deepseek 资料。先计算。
Action: calculator  {"expression": "(3+5)*2"}
Observation: 计算结果: 16.0

===== 第 2/5 步 =====
Thought: 计算完成得到 16，接下来用 search_docs 查询 deepseek 信息。
Action: search_docs  {"keyword": "deepseek"}
Observation: 找到资料:
- DeepSeek 的 OpenAI 兼容接口 base_url 为 https://api.deepseek.com ...

===== 第 3/5 步 =====
Thought: 两个子问题都已解决，汇总答案。
Action: finish  {"answer": "(3+5)*2=16；DeepSeek 的 base_url 是 https://api.deepseek.com"}

===== 最终答案 =====
(3+5)*2=16；DeepSeek 的 base_url 是 https://api.deepseek.com
```

**动手扩展**：把 `--max-steps` 改成 `2`，观察"达到最大轮次强制终止"的报错——这就是防烧钱兜底。任务改成"3 的 7 次方等于多少"考验多步计算。

> **为什么轮次保护是必须的**：模型可能一直"想"但永远不 `finish`。没有轮次上限，一次失控循环能烧掉几百次调用。

### 3.2 状态机 + 断点恢复（state_machine.py）

目标：把 Agent 的"阶段"显式建模，状态/上下文能落盘、能恢复，崩溃后从断点续跑。完整代码见 `code/03-agent-loop/state_machine.py`，核心如下：

```python
# code/03-agent-loop/state_machine.py（核心：迁移表 + 持久化 + 恢复）
TRANSITIONS = {
    ("Idle", "start"): "Running",
    ("Running", "step"): "Running",          # 内部步进
    ("Running", "wait"): "Waiting",          # 等待外部/人工输入
    ("Running", "interrupt"): "Interrupted", # 人工接管
    ("Running", "complete"): "Done",
    ("Running", "fail"): "Error",
    ("Waiting", "resume"): "Running",
    ("Interrupted", "resume"): "Running",    # 人工确认后恢复
    ("Interrupted", "cancel"): "Idle",       # 人工取消
    ("Error", "retry"): "Running",
    ("Done", "reset"): "Idle",
}

class StateMachine:
    def __init__(self, state="Idle", context=None):
        self.state = state
        self.context = context or {}   # 任务进度、中间结果
        self.history = []              # 迁移审计日志

    def trigger(self, event: str, **payload) -> str:
        key = (self.state, event)
        if key not in TRANSITIONS:
            raise InvalidTransition(f"非法迁移: {self.state} --{event}--> ?")
        old = self.state
        self.state = TRANSITIONS[key]
        self.context.update(payload)
        self.history.append({"event": event, "from": old, "to": self.state})
        return self.state

    def persist(self, path="state.json") -> Path:
        data = {"state": self.state, "context": self.context, "history": self.history}
        Path(path).write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        return Path(path)

    @classmethod
    def load(cls, path="state.json") -> "StateMachine":   # 崩溃重启后恢复
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(state=data["state"], context=data["context"])
```

**运行**：

```powershell
python state_machine.py
```

**预期输出**（示例）：

```text
===== 演示 1：完整生命周期 =====
[迁移] Idle         --start    --> Running
[迁移] Running      --step     --> Running
[迁移] Running      --interrupt--> Interrupted
[迁移] Interrupted  --resume   --> Running
[迁移] Running      --complete --> Done
终态: Done
[异常拦截] 非法迁移: Done --step--> ?（合法事件见 TRANSITIONS）

===== 演示 2：中断 → 崩溃 → 断点恢复 =====
[迁移] Running      --interrupt--> Interrupted
[持久化] 已保存到 state.json（当前状态: Interrupted）
---（模拟进程崩溃 / 重启，重新加载状态机）---
[恢复] 从 state.json 恢复，状态: Interrupted，上下文: {'progress': '2/3', ...}
[迁移] Interrupted  --resume   --> Running
[迁移] Running      --complete --> Done
```

**关键认知**：
- `state.json` 就是"断点"。生产环境把 `persist` 换成写 Redis/PG，`load` 换成查询——**Agent 崩溃后用户不感知**；
- `InvalidTransition` 让"非法跳状态"在开发期就暴露，而不是上线后静默出错；
- `history` 是天然审计日志（谁在什么时间触发了什么迁移）。

**动手扩展**：运行 `python state_machine.py --resume state.json`，体验"直接从一个断点文件恢复并跑到 Done"。

### 3.3 人工接管：『发送前确认』（interrupt_demo.py）

目标：在**不可逆操作执行前**暂停，人工确认才继续、取消则中止。完整代码见 `code/03-agent-loop/interrupt_demo.py`，两种实现核心如下：

```python
# code/03-agent-loop/interrupt_demo.py（核心：方式二 interrupt 异常 + 状态机）
class InterruptError(Exception):
    """中断信号：执行流在此暂停，由上层转交人工决策。"""
    def __init__(self, reason: str, payload: dict):
        super().__init__(reason)
        self.reason, self.payload = reason, payload

def send_with_interrupt(msg: dict) -> None:
    interrupt("发送邮件是不可逆操作，需要人工审批", {"msg": msg})
    send_message(msg)          # 只有人工确认后才会执行到这里

# 流程中：
try:
    send_with_interrupt(_draft_message())
except InterruptError as e:
    sm.trigger("interrupt", reason=e.reason)   # 状态切到 Interrupted，等待人工
    approved = input("批准发送？(y=批准 / n=拒绝): ").strip().lower() in ("y", "yes")
    if approved:
        sm.trigger("resume", approved=True)
        send_message(e.payload["msg"])         # 人工确认后真正执行
    else:
        sm.trigger("cancel", reason="人工拒绝")
```

**运行**（交互式体验暂停/继续/取消）：

```powershell
python interrupt_demo.py
# 依次输入 y / n，观察两种结果分支
# 跳过交互用：python interrupt_demo.py --auto-approve
```

**预期效果**：

```text
========== 发送前确认（方式一：节点内 input 询问） ==========
收件人: zhangsan@example.com
主题:   【周报】本周进展同步
正文:
本周完成：1) ReAct 循环；2) 状态机；3) 人工接管演示。下周计划：Codebase Agent。
======================================================
确认发送？(y=发送 / n=取消): y
[发送成功] 收件人=zhangsan@example.com 主题=【周报】本周进展同步
```

**关键认知**：
- interrupt 必须放在**副作用之前**——"发送前"确认，而不是"发送后"告知；
- 等待人工期间 **Agent 不产生任何 Token 消耗**（不会空转）；
- 生产环境把 `input()` 换成消息队列/审批 API，超时默认拒绝（防"审批人休假，邮件照样发"）。

**动手扩展**：把方式二里的输入改为 `timeout=10` 的限时等待，超时自动走 `cancel`——这就是"审批超时策略"的最小实现。

### 3.4 Codebase Agent（codebase_agent.py）

目标：对代码库做索引→切片→检索→LLM 问答，并演示"diff 预览→确认→写盘"的安全修改。完整代码见 `code/03-agent-loop/codebase_agent.py`，核心如下：

```python
# code/03-agent-loop/codebase_agent.py（核心：索引切片 + 安全修改）
def index_repo(root=".") -> list[dict]:
    """glob 收集 .py → 按 def/class 切块（符号级切片，超长二次切片）。"""
    chunks = []
    for path in sorted(Path(root).glob("**/*.py")):
        if "__pycache__" in path.parts:
            continue
        lines = path.read_text(encoding="utf-8").splitlines()
        for s, e in _split_blocks(lines):          # 每个函数/类一块
            text = "\n".join(lines[s - 1:e])
            chunks.append({"file": str(path), "start": s, "end": e,
                           "symbols": re.findall(r"\b(?:def|class)\s+(\w+)", text),
                           "text": text})
    return chunks

def apply_patch(path, old, new, dry_run=False, confirm=True) -> bool:
    """安全修改：diff 预览 → 人工确认 → 才写盘（读多写少）。"""
    content = Path(path).read_text(encoding="utf-8")
    if old not in content:
        print(f"[拒绝] 未找到目标文本，不进行任何修改")
        return False
    print("\n".join(difflib.unified_diff(
        content.splitlines(), content.replace(old, new, 1).splitlines(),
        fromfile=str(path), tofile=str(path))))
    if dry_run:
        return False
    if confirm and input("确认应用此修改？(y/n): ").strip().lower() not in ("y", "yes"):
        print("[已放弃] 未写盘")
        return False
    Path(path).write_text(content.replace(old, new, 1), encoding="utf-8")
    return True
```

**运行**：

```powershell
# 1) 索引（离线）：看看当前目录有哪些代码块
python codebase_agent.py index

# 2) 问答（需 Key）：检索相关代码 + LLM 回答
python codebase_agent.py ask "这个目录里有哪些工具函数？"

# 3) 安全修改演示（在临时文件上走完整流程，不污染仓库）
python codebase_agent.py patch-demo
```

**预期输出**（示例）：

```text
> python codebase_agent.py index
[索引] . 下共 33 个代码块:
  - codebase_agent.py:31-50 ['_split_blocks']
  - codebase_agent.py:51-76 ['index_repo']
  - codebase_agent.py:77-81 ['_tokenize']
  - codebase_agent.py:82-102 ['search']
  - codebase_agent.py:103-127 ['ask']
  ...
  - react_loop.py:44-... ['safe_eval']
  ...

> python codebase_agent.py ask "react_loop 里有哪些工具？"
[检索] 命中 2 个代码块:
  - .\react_loop.py:... 符号=['run_tool'] 得分=...
===== 回答 =====
react_loop.py 中有 calculator（安全四则运算）和 search_docs（本地知识库检索）两个工具，
由 run_tool 统一分发执行。

> python codebase_agent.py patch-demo
[演示] 目标文件（临时）: ...\example.py
========== diff 预览（...\example.py） =========
--- ...\example.py
+++ ...\example.py
@@ -1,2 +1,2 @@
 def add(a: int, b: int) -> int:
-    return a + b
+    return a + b  # 人工确认后的修改
==================================================
确认应用此修改？(y=应用 / n=放弃): y
[已应用] 修改已写入文件
```

**安全铁律**：
- **读多写少**：默认只读检索/问答，修改是显式、单条的；
- **先 diff 后写**：写盘前必须有人看到"改了什么"（`git diff` 同理）；
- **失败不写**：目标文本找不到就拒绝，绝不猜测性替换；
- 生产环境再加一道：`py_compile` 语法检查 + 测试通过才允许合入（第 07 章发布门禁）。

---

## 4. 最佳实践

1. **循环必有轮次上限**：任何 Agent 循环都必须有 `max_steps` 兜底，防止"永远不 finish"烧钱；达到上限时明确报错而不是静默返回；
2. **死循环要"指纹检测"**：记录最近 N 步 `(action, action_input)` 指纹，连续重复即强制终止——比只靠轮次上限更早止损；
3. **工具结果必截断**：Observation 超长（如 `cat` 整个文件）会撑爆上下文，按 token 预算截断或摘要（第 04 章细化）；
4. **状态迁移显式建模**：用状态机而非散落的 `if`；**非法迁移直接抛异常**，让错误在开发期暴露，不上线后静默；
5. **状态与上下文一起持久化**：只存 `state` 不存 `context` 等于没存——断点续跑要的是"状态 + 进度 + 中间结果"；
6. **interrupt 放在副作用之前**：审批必须在"发邮件/扣款/写文件"动作之前，且审批要留痕、要支持超时策略（超时默认拒绝）；
7. **Codebase Agent 读多写少**：默认只读，修改走 `diff 预览 → 确认 → 写盘`，找不到目标就拒绝，绝不猜测性改写；
8. **逐步留日志**：每轮把 Thought/Action/Observation 打印或结构化落日志——这是调试 Agent 行为的唯一线索（第 06 章做成 Trace）。

---

## 5. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| Agent 死循环、一直调工具不结束 | 模型在原地打转 / 没收到有效 Observation | 最大轮次上限 + 连续重复动作指纹检测（3.1） |
| 一次任务烧了几百次调用 | 循环无上限 / Observation 太长反复回填 | `max_steps` 收紧；Observation 截断；结果缓存 |
| 进程崩溃后任务全丢 | 进度只存在内存 | 状态 + 上下文落盘（3.2 `persist`），启动时 `load` 恢复 |
| 状态乱跳、行为不可预期 | 散落 `if` 判断状态，缺少迁移校验 | 状态机 + 非法迁移抛异常（3.2 `InvalidTransition`） |
| 邮件/扣款没经审批就执行了 | interrupt 放在副作用之后或根本没做 | 确认节点必须放在不可逆操作**之前**（3.3） |
| 审批人不在，任务永远挂起 | Waiting 状态无超时 | 限时等待，超时自动取消/降级（3.3 扩展） |
| 改代码把仓库改坏了 | 直接写盘、无预览、无校验 | diff 预览 + 确认 + 找不到目标就拒绝（3.4）；改完跑 `py_compile` |
| 模型输出的 action 解析失败 | 模型返回非 JSON / 工具名编造 | `response_format=json_object` + 校验失败反喂重试（第 01 章） |
| Observation 过长导致上下文爆掉 | 工具输出未截断 | 按 token 截断/摘要（第 04 章上下文预算） |
| 恢复后上下文错乱 | 只恢复了状态没恢复 messages | context 里同时存对话历史/断点信息 |

---

## 6. 适用与不适用场景

### Agent Loop / 状态机 适用
- 任务需要**多步推理 + 工具调用**（查资料→计算→汇总）
- 长耗时任务需要**暂停/恢复、人工审批、崩溃续跑**
- 多个子流程需要**条件分支 / 循环重试**，且要可控可审计
- 需要**人机协作**：Agent 干活、人在关键节点把关

### Agent Loop / 状态机 不适用
- **单轮问答**：一个问题一次回答，上循环纯属过度设计（第 01 章 Gateway 直出即可）
- **纯流水线**：步骤固定、无分支无人工，用普通函数编排比状态机简单
- **强实时低延迟**：循环多次调用模型，延迟翻倍，不适合 <1s 响应要求
- **无副作用的小工具**：只读、一次性的脚本，不需要 interrupt 与持久化

### 决策流程

```mermaid
flowchart TD
    A[要做一个 Agent] --> B{任务需要多步 / 调用工具?}
    B -- 否 --> C[单轮问答即可<br/>第 01 章 Gateway]
    B -- 是 --> D{需要暂停恢复 / 人工审批 / 崩溃重建?}
    D -- 是 --> E[状态机 + interrupt<br/>3.2 + 3.3]
    D -- 否 --> F[最小 ReAct 循环<br/>3.1]
    E --> G{要操作代码库?}
    F --> G
    G -- 是 --> H[Codebase Agent<br/>3.4]
    G -- 否 --> I[完成]
```

---

## 7. 自测题与面试题

**动手自测**：

1. **给 react_loop.py 增加第 3 个工具**（如 `get_current_time`：返回当前时间），让模型能回答"现在几点 + 昨天日期"
   **答案**：在 `TOOLS` 列表加一条 Schema，`run_tool` 里加一个分支（`import datetime` 返回 `datetime.now()`）；不用改主循环——这就是"工具注册"与"循环"解耦的好处（第 02 章注册思路）。
   【复习指引】回看本章"3.1 最小 ReAct 循环"。

2. **让 state_machine.py 支持"等待超时自动恢复"**：Waiting 状态超过 10 秒未收到输入，自动 resume 并用默认值继续
   **答案**：在 `Waiting` 分支外记录 `entered_at`，`trigger("wait")` 后 `time.sleep(10)` 内轮询输入队列；超时则直接 `trigger("resume", input=default)`——注意：超时自动继续是"兜底策略"，高风险操作应超时默认 `cancel` 而非 `resume`。
   【复习指引】回看本章"3.2 状态机"与"1.4 人工接管"。

3. **把 interrupt_demo.py 的方式二改成"超时默认拒绝"**（审批 10 秒无响应自动取消）
   **答案**：把 `input()` 换成 `select`/线程+`timeout` 的限时等待，超时置 `approved=False` 走 `cancel`；同时在 `Interrupted` 状态记录 `expires_at`，恢复时先检查是否过期。这就是生产审批流的最小雏形。
   【复习指引】回看本章"3.3 人工接管"。

4. **给 codebase_agent.py 的 apply_patch 增加"应用前语法检查"**：写盘前对改后的文件跑 `py_compile`，编译失败则拒绝写入
   **答案**：写盘前把新内容写入 `tempfile` 再 `python -m py_compile`（或 `compile(new_text, path, "exec")`），失败即 `return False` 并打印错误；只有编译通过才写回原文件——这就是"安全修改"的第三道闸。
   【复习指引】回看本章"3.4 Codebase Agent"与"4. 最佳实践第 7 条"。

**面试延伸（Agent 方向高频）**：

- **ReAct 是什么？和 Chain-of-Thought 有什么区别？**
  **答案**：CoT 只在"推理"层面展开思考链，不与环境交互；ReAct = Reasoning + Acting，循环四步 Thought→Action→Observation→更新状态，能调用工具、观察真实结果再继续，适合需要外部信息/工具的任务。工程上 ReAct 更接近"能动手的 Agent"，CoT 是"更强的思考"。
  【难度】中级　【考察点】Agent 范式理解　【复习指引】回看本章"1.2 ReAct 范式"。

- **Agent 死循环怎么防？**
  **答案**：三道防线：①最大轮次上限（硬性兜底，超限强制终止并报错）；②重复动作指纹检测（连续 N 步相同 `(action, action_input)` 即判定原地打转）；③工具结果缓存 + Observation 截断（避免模型因拿不到新信息而重试同一工具）。生产上还要监控单任务调用次数/Tokens 并告警。
  【难度】中级　【考察点】循环控制与成本治理　【复习指引】回看本章"3.1 双层保护"与"5. 常见问题"。

- **状态持久化与崩溃恢复怎么实现？**
  **答案**：核心是"状态 + 上下文 + 历史"三件套序列化：状态机当前 `state`、任务 `context`（进度、中间结果）、迁移 `history`（审计）。实现：①事件触发时同步/异步落库（JSON 文件 / Redis / PG）；②进程启动时先 `load` 恢复状态机再继续；③注意幂等——恢复后重放历史或记录 `checkpoint` 避免重复执行副作用；④写盘要原子（先写临时文件再 rename），防写一半崩溃损坏状态。
  【难度】中高级　【考察点】可靠性与容灾设计　【复习指引】回看本章"3.2 状态机 + 断点恢复"。

- **人工接管（interrupt）如何实现？什么时候必须用？**
  **答案**：实现三要素：①**位置**——interrupt 必须放在副作用执行**之前**；②**机制**——节点内确认（简单）或抛 `InterruptError` 让状态机切到 `Interrupted/Waiting`（可断点续跑）；③**策略**——确认/拒绝/超时默认值 + 审批留痕。**必须用**的场景：不可逆操作（发邮件、扣款、删数据、改生产代码）、超出权限范围的动作、高成本动作（大批量调用/长时间运行）。
  【难度】中高级　【考察点】Agent 安全与人机协作　【复习指引】回看本章"1.4 人工接管"与"3.3 发送前确认"。

---

## 8. 本章小结

- 本章让 Agent 从"单轮问答"升级为"**可自主规划、多步执行**"的工作流：核心是 **ReAct 循环**（Thought→Action→Observation→更新状态）与**显式终止条件**（轮次上限 + 重复动作检测）；
- **状态机**把长任务的"阶段"显式建模：状态/事件/迁移 + JSON 持久化，让 Agent **可暂停、可恢复、崩溃可重建**；
- **interrupt 人工接管**在不可逆操作前强制暂停，把控制权交还人工，是 Agent 安全性的最后一道闸；
- **Codebase Agent** 展示了代码感知（索引/切片/检索/问答）与安全修改（diff 预览 → 确认 → 写盘，读多写少）的完整形态。

**进入下一章前，你应该能**：30 分钟内写一个带轮次保护的最小 ReAct 循环；用状态机让任务支持中断/恢复/崩溃续跑；在关键节点接入人工确认；对一个代码库做索引问答并安全地演示一次"预览后修改"。

下一章：[04-Context-Memory与Codebase-RAG.md](04-Context-Memory与Codebase-RAG.md) —— 解决"上下文装不下、记忆存不住"：上下文预算、短期/长期记忆与代码 RAG。
