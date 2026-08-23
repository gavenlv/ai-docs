# 03-agent-loop · 第 03 章配套代码：Agent Loop、状态机与 Codebase Agent

第 03 章配套代码。目录结构：

```
03-agent-loop/
├── react_loop.py        # 最小 ReAct 循环（Thought→Action→Observation，最大轮次保护）
├── state_machine.py     # 状态机：状态/迁移/JSON 持久化/断点恢复（离线可跑）
├── interrupt_demo.py    # 人工接管：『发送前确认』节点（离线可跑）
├── codebase_agent.py    # Codebase Agent：索引/检索/问答/安全修改（diff 预览后确认）
├── requirements.txt
└── README.md
```

> 说明：`react_loop.py` 与 `codebase_agent.py` 通过 `sys.path` 复用第 01 章
> `code/01-llm-gateway/llm_client.py` 的 `LLMClient`；`state_machine.py` 与
> `interrupt_demo.py` 不依赖 LLM，可完全离线运行。

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"    # 仅 react_loop / codebase_agent ask 需要
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 / 预期效果 |
|------|------|----------------|
| react_loop.py | `python react_loop.py "计算 (3+5)*2，然后查一下 deepseek 的 base_url"` | ReAct 循环：逐步打印 Thought / Action / Observation，最后输出最终答案 |
| state_machine.py | `python state_machine.py` | 演示 1 完整生命周期 + 演示 2 中断→崩溃→断点恢复；生成 `state.json` |
| state_machine.py | `python state_machine.py --resume state.json` | 从断点文件直接恢复并跑到 Done |
| interrupt_demo.py | `python interrupt_demo.py` | 弹出『发送前确认』，输入 y/n 体验人工接管 |
| interrupt_demo.py | `python interrupt_demo.py --auto-approve` | 跳过人工确认（CI 场景） |
| codebase_agent.py | `python codebase_agent.py index` | 索引当前目录 .py 文件，打印切片摘要（离线） |
| codebase_agent.py | `python codebase_agent.py ask "这个目录里有哪些工具函数？"` | 检索相关代码块 + LLM 问答（需 Key） |
| codebase_agent.py | `python codebase_agent.py patch-demo` | 演示安全修改：diff 预览 → 确认 → 写盘（临时文件，零污染） |

### 预期效果示例

`python state_machine.py` 输出片段：

```text
[迁移] Idle         --start    --> Running
[迁移] Running      --step     --> Running
[迁移] Running      --interrupt--> Interrupted
[持久化] 已保存到 state.json（当前状态: Interrupted）
[恢复] 从 state.json 恢复，状态: Interrupted，上下文: {'progress': '2/3', ...}
```

## 常见问题

- **ModuleNotFoundError: llm_client**：必须从 `code/03-agent-loop/` 目录内运行，
  且第 01 章 `code/01-llm-gateway/llm_client.py` 存在（同仓库必须保留）。
- **401 Unauthorized**：未设置 `DEEPSEEK_API_KEY` 或 Key 错误；仅离线演示文件不需要 Key。
- **interrupt_demo 等待输入卡住**：正常现象——人工接管就是"暂停等决策"；
  想跳过交互用 `--auto-approve`。
- **ReAct 死循环 / 达不到 finish**：模型在原地打转时会触发"连续 3 步重复动作"
  检测强制终止；也可用 `--max-steps` 收紧轮次上限。
- **codebase_agent ask 检索不到**：关键词与注释/符号不匹配，可换更宽泛的问法；
  `index` 子命令可先查看当前库里有哪些切片。
