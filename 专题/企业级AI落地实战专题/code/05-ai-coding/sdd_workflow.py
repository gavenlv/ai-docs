# 专题/企业级AI落地实战专题/code/05-ai-coding/sdd_workflow.py
"""SDD（Spec-Driven Development）四阶段流程演示脚本。

用法：
    python sdd_workflow.py           # 无需 API Key：内置规则模板演示
    python sdd_workflow.py --api     # 需要 DEEPSEEK_API_KEY：计划/任务由 LLM 生成

演示内容：
    阶段1 Spec（规格） -> 阶段2 Plan（计划） -> 阶段3 Tasks（任务） -> 阶段4 Implement（实现）
每个阶段产物都会打印，帮助理解"先规格后代码、小任务小评审"的工程形态。
"""
import os
import re
import sys
from dataclasses import dataclass, field
from typing import Dict, List

# ---------- 阶段产物定义 ----------

@dataclass
class Spec:
    """阶段 1 产物：规格（来自 spec_template.md 结构）。"""
    title: str
    goals: List[str] = field(default_factory=list)
    acceptance: List[str] = field(default_factory=list)   # 验收标准
    non_goals: List[str] = field(default_factory=list)

@dataclass
class Plan:
    """阶段 2 产物：计划（技术方案）。"""
    approach: str
    files: List[str] = field(default_factory=list)
    risks: List[str] = field(default_factory=list)

@dataclass
class Task:
    """阶段 3 产物：任务（含完成定义 DoD）。"""
    tid: str
    summary: str
    dod: str

@dataclass
class Implementation:
    """阶段 4 产物：实现。"""
    task: Task
    code: str
    tests_passed: bool = False


# ---------- 演示用规格文本 ----------

DEMO_SPEC_TEXT = """# 规格：订单查询接口

## 1. 问题陈述
订单详情接口串行查询 5 张表，P95 延迟 1.2s，高峰时拖垮主库。

## 2. 目标
- 订单详情接口 P95 延迟降至 500ms 以内
- 不改变现有返回字段结构，客户端零改动

## 3. 非目标
- 不做移动端适配
- 不做历史订单全量数据迁移

## 4. 约束与前置条件
- 技术栈：Python 3.9+ / FastAPI
- 数据约束：订单表约 5000 万行

## 5. 验收标准
- GIVEN 用户已登录 WHEN 请求订单详情 THEN 返回 200 且含订单项列表
- GIVEN 订单不存在 WHEN 请求详情 THEN 返回 404 与统一错误码
- GIVEN 并发 200 请求 WHEN 压测 5 分钟 THEN P95 延迟 < 500ms 且无 5xx
"""


# ---------- 阶段 1：Spec ----------

def parse_spec(text: str) -> Spec:
    """从规格文本解析出 目标/验收标准/非目标（教学演示：按 ## 节抽取）。"""
    spec = Spec(title=text.splitlines()[0].replace("# 规格：", "").strip())
    section, buf = None, []
    for line in text.splitlines():
        if line.startswith("## "):
            if section and buf:
                getattr(spec, section, []).extend(buf)   # 逐条追加，保持每条独立
            heading = re.sub(r"^\s*\d+[.、．]\s*", "", line[3:].strip())  # 去掉序号
            section = {"目标": "goals", "验收标准": "acceptance",
                       "非目标": "non_goals"}.get(heading)
            buf = []
        elif line.strip().startswith(("-", "•", "GIVEN")):
            buf.append(line.strip().lstrip("- •"))
    if section and buf:
        getattr(spec, section, []).extend(buf)
    return spec


# ---------- 阶段 2：Plan ----------

def make_plan(spec: Spec, use_api: bool = False) -> Plan:
    """基于规格生成计划。use_api=True 时调用 LLM，否则用规则模板（演示用）。"""
    if use_api:
        return _plan_with_llm(spec)
    slug = spec.title.lower().replace(" ", "_")
    return Plan(
        approach=f"新建独立模块实现「{spec.title}」，不触碰存量文件",
        files=[f"src/{slug}.py", f"tests/test_{slug}.py"],
        risks=["验收标准需逐条映射为测试用例",
               "需确认是否已有同类工具函数可复用"],
    )


def _plan_with_llm(spec: Spec) -> Plan:
    """调用 LLM 生成计划（需要环境变量 DEEPSEEK_API_KEY）。"""
    from openai import OpenAI  # 延迟导入：无 Key 时不影响规则模式运行

    api_key = os.environ.get("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("--api 模式需要环境变量 DEEPSEEK_API_KEY")
    client = OpenAI(api_key=api_key, base_url="https://api.deepseek.com")
    prompt = (
        f"你是资深架构师。基于以下规格输出实施计划，格式：\n"
        f"方案：<一句话>\n文件：<逗号分隔>\n风险：<逗号分隔>\n\n规格：{spec}"
    )
    resp = client.chat.completions.create(
        model="deepseek-chat", messages=[{"role": "user", "content": prompt}],
        temperature=0.3)
    content = resp.choices[0].message.content or ""
    approach = next((l[3:] for l in content.splitlines() if l.startswith("方案")), "LLM 生成方案")
    files = next((l[3:].split(",") for l in content.splitlines() if l.startswith("文件")), ["src/main.py"])
    risks = next((l[3:].split(",") for l in content.splitlines() if l.startswith("风险")), ["待评估"])
    return Plan(approach=approach, files=[f.strip() for f in files],
                risks=[r.strip() for r in risks])


# ---------- 阶段 3：Tasks ----------

def plan_to_tasks(plan: Plan) -> List[Task]:
    """按计划拆成可独立验证的小任务，每个任务带完成定义（DoD）。"""
    return [
        Task("T1", "实现核心函数", "函数存在且通过全部验收标准对应用例"),
        Task("T2", "补充边界测试", "空输入/异常路径用例通过"),
        Task("T3", "跑 lint 与全量测试", "lint 无 error，测试全绿"),
    ]


# ---------- 阶段 4：Implement ----------

def implement(task: Task, spec: Spec) -> Implementation:
    """模拟实现：演示用模板代码；真实场景由 AI 在 Harness 约束下生成。"""
    func_name = spec.title.lower().replace(" ", "_")
    code = (f"def {func_name}():\n"
            f"    \"\"\"{task.summary}（规格: {spec.title}）\"\"\"\n"
            f"    return 'ok'  # 教学演示，真实逻辑由 AI 生成\n")
    # 模拟"测试通过"：验收标准非空即认为有对应用例
    return Implementation(task=task, code=code, tests_passed=len(spec.acceptance) > 0)


# ---------- 主流程 ----------

def run_pipeline(use_api: bool = False) -> None:
    print("=" * 60)
    print("SDD 四阶段流程演示（规格 → 计划 → 任务 → 实现）")
    print("=" * 60)

    # 阶段 1
    spec = parse_spec(DEMO_SPEC_TEXT)
    print(f"\n[阶段1 Spec] 标题: {spec.title}")
    print(f"[阶段1 Spec] 目标: {len(spec.goals)} 条 / 验收标准: {len(spec.acceptance)} 条 / 非目标: {len(spec.non_goals)} 条")
    for i, acc in enumerate(spec.acceptance, 1):
        print(f"  {i}. {acc}")

    # 阶段 2
    plan = make_plan(spec, use_api=use_api)
    print(f"\n[阶段2 Plan] 方案: {plan.approach}")
    print(f"[阶段2 Plan] 涉及文件: {', '.join(plan.files)}")
    print(f"[阶段2 Plan] 风险: {', '.join(plan.risks)}")

    # 阶段 3
    tasks = plan_to_tasks(plan)
    print(f"\n[阶段3 Tasks] 共 {len(tasks)} 个任务")
    for t in tasks:
        print(f"  {t.tid} {t.summary}（DoD: {t.dod}）")

    # 阶段 4
    print(f"\n[阶段4 Implement] 逐任务实现:")
    for t in tasks:
        impl = implement(t, spec)
        print(f"  {t.tid} 完成，测试通过: {impl.tests_passed}")
        print(f"     代码预览: {impl.code.splitlines()[1].strip() if impl.code else ''}")

    print("\n" + "=" * 60)
    print("SDD 关键认知：每个阶段产物都可评审、可回滚、可审计。")
    print("真实落地时，阶段 4 由 AI 编程工具（Claude Code / Codex / Cursor）在 Harness 约束下完成。")
    print("=" * 60)


if __name__ == "__main__":
    run_pipeline(use_api="--api" in sys.argv[1:])
