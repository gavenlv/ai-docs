# 05-ai-coding · 第 05 章：AI 编程落地与工程流程

第 05 章配套代码。目录结构：

```
05-ai-coding/
├── spec_template.md      # SDD 规格模板（阶段1：先写规格，含非目标与可测验收标准）
├── CLAUDE.md.example     # System Prompt 支柱示例（复制为 CLAUDE.md 即可被工具自动加载）
├── review_checklist.md   # AI 代码评审清单（正确性/安全/性能/可维护/测试/合规 六类）
├── sdd_workflow.py       # SDD 四阶段流程演示脚本（规格→计划→任务→实现）
├── requirements.txt      # 仅 --api 模式需要（openai SDK）
└── README.md
```

## 环境准备

```powershell
# 仅 sdd_workflow.py 的 --api 模式需要
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"   # --api 模式需要
```

> 安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git。

## 运行方式

| 文件 | 命令 | 说明 / 预期效果 |
|------|------|-----------------|
| sdd_workflow.py | `python sdd_workflow.py` | 无需 Key。完整跑一遍 SDD 四阶段：打印规格（标题/验收标准）、计划（方案/文件/风险）、任务（3 个含 DoD）、实现（测试通过标记） |
| sdd_workflow.py | `python sdd_workflow.py --api` | 需 Key。计划与风险由 deepseek 生成，对比"LLM 计划"与"规则模板"的差异 |
| spec_template.md | 直接编辑 | 填成你手头真实需求，作为 AI 编程前的规格输入 |
| CLAUDE.md.example | 复制为 CLAUDE.md | 让 Claude Code / Cursor 等工具在会话开始时自动加载团队规范 |
| review_checklist.md | 直接使用 | AI 预审跑 A~F 全部，人工终审聚焦业务正确性/安全/改动范围 |

### sdd_workflow.py 预期输出（节选）

```text
============================================================
SDD 四阶段流程演示（规格 → 计划 → 任务 → 实现）
============================================================

[阶段1 Spec] 标题: 订单查询接口
[阶段1 Spec] 目标: 2 条 / 验收标准: 3 条 / 非目标: 2 条
  1. GIVEN 用户已登录 WHEN 请求订单详情 THEN 返回 200 且含订单项列表
  2. GIVEN 订单不存在 WHEN 请求详情 THEN 返回 404 与统一错误码
  3. GIVEN 并发 200 请求 WHEN 压测 5 分钟 THEN P95 延迟 < 500ms 且无 5xx

[阶段2 Plan] 方案: 新建独立模块实现「订单查询接口」，不触碰存量文件
[阶段2 Plan] 涉及文件: src/订单查询接口.py, tests/test_订单查询接口.py
[阶段2 Plan] 风险: 验收标准需逐条映射为测试用例, 需确认是否已有同类工具函数可复用

[阶段3 Tasks] 共 3 个任务
  T1 实现核心函数（DoD: 函数存在且通过全部验收标准对应用例）
  T2 补充边界测试（DoD: 空输入/异常路径用例通过）
  T3 跑 lint 与全量测试（DoD: lint 无 error，测试全绿）

[阶段4 Implement] 逐任务实现:
  T1 完成，测试通过: True
  T2 完成，测试通过: True
  T3 完成，测试通过: True
```

## 常见问题

- **sdd_workflow.py --api 报 `缺少环境变量 DEEPSEEK_API_KEY`**：先 `$env:DEEPSEEK_API_KEY = "sk-..."` 再运行；不带 `--api` 则完全不需要 Key。
- **sdd_workflow.py --api 返回的 Plan 解析为空**：deepseek 输出格式不满足"方案：/文件：/风险："前缀时，代码会用默认值兜底，不会崩溃；可在 `_plan_with_llm` 中调整 prompt 让输出更结构化。
- **CLAUDE.md 怎么生效**：Claude Code 会自动读取仓库根目录的 `CLAUDE.md`；Cursor 需在设置中开启读取 `AGENTS.md/CLAUDE.md`（不同版本入口略有差异）；GitHub Copilot 读取 `.github/copilot-instructions.md`——把同一套规范复制到对应文件即可。
- **评审清单怎么用起来**：先让 AI 按 review_checklist.md 逐项扫描并输出问题清单（AI 预审），人工只复核"业务正确性 + B 类安全项 + 改动范围"三点，不要逐行读样板代码。
