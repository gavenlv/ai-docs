# 05-multi-agent · Multi-Agent、Skill 与 Agent Eval

第 05 章配套代码：多 Agent 协作编排 + Skill 机制 + LLM-as-a-Judge 评估与门禁。

## 目录结构

```
05-multi-agent/
├── skills.py           # Skill 机制：技能注册 / 清单 / 按需装载（无需 Key）
├── manager_worker.py   # Manager-Worker 编排：拆解 -> 分发 -> 执行 -> 汇总
├── debate_agents.py    # 辩论/评审模式：多视角评审 + 仲裁综合
├── eval_set.py         # 评估集：24 条用例（fact/code/math/writing/summary/classify/safety）
├── judge.py            # LLM-as-a-Judge：四维评分 + 规则校验对照（含偏差规避）
├── eval_runner.py      # 评估运行器：跑用例 -> 打分 -> 成功率/分项报告 -> 门禁
├── requirements.txt
└── README.md
```

> 依赖第 01 章 `code/01-llm-gateway/llm_client.py`（通过 `sys.path` 复用，仅需 `openai`）。

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 |
|------|------|------|
| skills.py | `python skills.py` | 技能注册与按需装载演示（**无需 Key**） |
| eval_set.py | `python eval_set.py` | 打印评估集规模与分类分布（**无需 Key**） |
| eval_runner.py | `python eval_runner.py --mock` | 离线验证评估流水线（**无需 Key**） |
| manager_worker.py | `python manager_worker.py` | Manager-Worker 协作 Demo |
| debate_agents.py | `python debate_agents.py` | 双视角评审 + 仲裁综合 |
| judge.py | `python judge.py` | 单用例打分演示 |
| eval_runner.py | `python eval_runner.py --limit 6` | 跑前 6 条用例并出报告 |
| eval_runner.py | `python eval_runner.py --category code` | 只跑代码类用例 |

### 预期效果

- `skills.py`：输出技能清单，任务「帮我算一下 (12+34)*5」只装载 `calculator` 技能并算出 `230`；
- `eval_runner.py --mock`：24 条用例全部离线跑通，输出 `success_rate`、四维均分、`gate: PASS/FAIL`，报告写入 `eval_report.json`；
- `eval_runner.py --limit 6`（真实调用）：约 6 次生成 + 6 次评审，输出各用例通过情况与分项均分。

## 常见问题

- **缺少环境变量 DEEPSEEK_API_KEY**：先 `$env:DEEPSEEK_API_KEY = "sk-你的key"`；评估验证可先用 `--mock` 离线跑。
- **想省钱**：用 `--limit 6` 或 `--category code` 缩小评估集。
- **`sys.path` 找不到 llm_client**：请保持 `01-llm-gateway` 与 `05-multi-agent` 在 `code/` 下同级（即保持本专题目录结构）。
- **关键词规则校验误报**：`rule_check` 是粗筛通道，生产以 LLM-as-a-Judge 结果为准。
