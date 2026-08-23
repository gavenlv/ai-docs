# 专题/AI-Agent开发专题/code/01-llm-gateway/prompt_templates.py
"""Prompt 模板库：集中管理可复用的 System Prompt，参数化渲染。

要点：模板 = 可复用的"岗位说明书"；升级走版本管理与灰度（第 06 章展开）。
"""
from typing import Optional


class PromptTemplates:
    """集中管理 System Prompt：可复用、可版本化。"""

    TRANSLATOR = "你是一位专业{lang}翻译。只输出译文，不解释、不添加任何说明。"
    EXTRACTOR = "你是信息抽取助手。从用户输入中提取 {fields}，只输出 JSON，不要任何解释。"
    AGENT_BASE = (
        "你是 {role}。你只能基于给定资料与工具结果回答，"
        "不确定时明确说不知道，禁止编造。"
    )

    @classmethod
    def render(cls, name: str, **kwargs) -> str:
        """按模板名渲染。name 大小写不敏感。"""
        template: Optional[str] = getattr(cls, name.upper(), None)
        if template is None:
            raise KeyError(f"未知模板: {name}")
        return template.format(**kwargs)


if __name__ == "__main__":
    print(PromptTemplates.render("translator", lang="中英互译"))
    print(PromptTemplates.render("agent_base", role="客服助手"))
