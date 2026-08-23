# 专题/AI-Agent开发专题/code/05-multi-agent/skills.py
"""Skill 机制：技能注册与按需装载。

Skill = 把"完成一类任务的能力"封装为可复用模块（描述 + 工具 + 执行流程）。
本文件演示：
1. 把多个技能注册进技能库（SkillRegistry）；
2. 查看技能清单 manifest（模型只能看到"名字 + 描述"，看不到全部实现细节）；
3. 按任务关键词"按需装载"最相关的技能——避免一次把全部技能塞进上下文稀释注意力。

用法：
    python skills.py

输出示例：
    [技能清单] calculator: 进行数学四则运算并返回结果
    任务「帮我算一下 (12+34)*5」按需装载 -> calculator
    (12+34)*5 = 230
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Skill:
    """一个可复用技能：名字 + 描述 + 触发关键词 + 执行逻辑。"""

    name: str
    description: str
    keywords: List[str] = field(default_factory=list)

    def manifest(self) -> Dict[str, str]:
        """技能清单条目：只暴露名字与描述，供模型/调度器选择。"""
        return {"name": self.name, "description": self.description}

    def run(self, params: Dict[str, Any]) -> str:
        """执行技能，返回结果文本。子类应重写。"""
        raise NotImplementedError


class CalculatorSkill(Skill):
    """计算器技能：只允许数字与四则运算符（白名单防注入）。"""

    def __init__(self):
        super().__init__(
            name="calculator",
            description="进行数学四则运算并返回结果",
            keywords=["计算", "运算", "加法", "乘法", "math", "calculate"],
        )

    def run(self, params: Dict[str, Any]) -> str:
        expr = str(params.get("expression", "")).strip()
        if not re.fullmatch(r"[\d+\-*/().\s]+", expr):   # 白名单校验
            return "错误：表达式包含非法字符"
        try:
            return f"{expr} = {eval(expr)}"
        except Exception as e:                            # noqa: S307 演示用
            return f"计算失败：{e}"


class WebSearchSkill(Skill):
    """网络搜索技能（演示：返回模拟结果，生产环境替换为真实搜索 API）。"""

    def __init__(self):
        super().__init__(
            name="web_search",
            description="搜索互联网获取最新信息",
            keywords=["搜索", "查询", "最新", "新闻", "search", "web"],
        )

    def run(self, params: Dict[str, Any]) -> str:
        query = str(params.get("query", ""))
        return f"[模拟搜索结果] 关于「{query}」的 3 条结果（演示数据，请接入真实搜索 API）"


class CodeSearchSkill(Skill):
    """代码检索技能（演示：在示例代码行里按关键词匹配）。"""

    def __init__(self):
        super().__init__(
            name="code_search",
            description="在代码仓库中按关键词搜索相关代码片段",
            keywords=["代码", "搜索", "查找", "函数", "find", "grep"],
        )
        self._index = [
            "def greet(name): return f'hello {name}'",
            "def add(a, b): return a + b",
            "class Worker: def execute(self, task): ...",
            "class Manager: def decompose(self, task): ...",
        ]

    def run(self, params: Dict[str, Any]) -> str:
        keyword = str(params.get("keyword", ""))
        hits = [ln for ln in self._index if keyword in ln]
        if not hits:
            return f"未找到包含「{keyword}」的代码"
        return "匹配结果:\n" + "\n".join(f"  {ln}" for ln in hits)


class SkillRegistry:
    """技能库：注册、查看清单、按需装载。"""

    def __init__(self):
        self._skills: Dict[str, Skill] = {}

    def register(self, skill: Skill) -> None:
        self._skills[skill.name] = skill

    def list_manifests(self) -> List[Dict[str, str]]:
        return [s.manifest() for s in self._skills.values()]

    def load(self, name: str) -> Skill:
        return self._skills[name]

    def select(self, task: str, topk: int = 2) -> List[Skill]:
        """按任务文本与技能关键词的命中数排序，返回最相关的 topk 个技能。"""
        scored = []
        for skill in self._skills.values():
            score = sum(1 for kw in skill.keywords if kw.lower() in task.lower())
            if score > 0:
                scored.append((score, skill))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [s for _, s in scored[:topk]]


def main():
    registry = SkillRegistry()
    registry.register(CalculatorSkill())
    registry.register(WebSearchSkill())
    registry.register(CodeSearchSkill())

    print("[技能清单]")
    for m in registry.list_manifests():
        print(f"  - {m['name']}: {m['description']}")

    task = "帮我算一下 (12+34)*5 等于多少"
    loaded = registry.select(task)
    print(f"\n任务「{task}」按需装载 -> {[s.name for s in loaded]}")

    for skill in loaded:
        print(skill.run({"expression": "(12+34)*5"}))


if __name__ == "__main__":
    main()
