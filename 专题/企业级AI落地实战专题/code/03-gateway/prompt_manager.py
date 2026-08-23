# -*- coding: utf-8 -*-
"""Prompt 资产化: 提示词版本管理（注册 / 发版 / 渲染 / 回滚 / 变更审计）。

把 Prompt 当代码管:
- 每个 Prompt 有名称 + 草稿(draft) + 若干正式版本(v1.0, v1.1 ...);
- 变更记录: 谁改的 / 什么时候 / 为什么;
- 线上永远知道跑的是哪个版本, 出问题可一键回滚;
- 模板渲染用 {变量} 占位, 禁止业务代码拼字符串。

运行: python prompt_manager.py
"""
from __future__ import annotations

import hashlib
import re
import time
from typing import Dict, List, Optional


def _now() -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S")


def _sha256(content: str) -> str:
    return hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]


class Prompt:
    """一个 Prompt 资产: 草稿 + 版本链。"""

    def __init__(self, name: str, content: str, author: str, comment: str) -> None:
        self.name = name
        self.draft = content
        self.draft_author = author
        self.draft_comment = comment
        self.versions: List[Dict] = []   # 按时间先后: 从旧到新
        self._current: Optional[str] = None  # 当前线上版本号

    @property
    def active_content(self) -> str:
        """当前生效内容: 优先线上版本, 否则草稿。"""
        for v in reversed(self.versions):
            if v["version"] == self._current:
                return v["content"]
        return self.draft

    def _next_version(self) -> str:
        """下一个发布版本号: 在最新已发布版本上 minor+1 (v1.0 → v1.1)。"""
        if not self.versions:
            return "v1.0"
        last = self.versions[-1]["version"]
        m = re.match(r"^v(\d+)\.(\d+)$", last)
        return f"v{m.group(1)}.{int(m.group(2)) + 1}"

    def release(self, author: str, comment: str = "") -> str:
        """把当前草稿冻结为一个正式版本(语义化版本递增)。"""
        version = self._next_version()
        self.versions.append({
            "version": version, "content": self.draft,
            "sha256": _sha256(self.draft),
            "author": author, "comment": comment or f"发布 {version}",
            "released_at": _now(),
        })
        self._current = version
        return version

    def update_draft(self, content: str, author: str, comment: str) -> str:
        """更新草稿(不动线上版本), 返回下一个发布版本的预览号。"""
        self.draft = content
        self.draft_author = author
        self.draft_comment = comment
        return self._next_version()

    def rollback(self, version: str) -> bool:
        """回滚到指定已发布版本。"""
        if any(v["version"] == version for v in self.versions):
            self._current = version
            return True
        return False


class PromptManager:
    """Prompt 资产库: 管理多个 Prompt 的版本与变更审计。"""

    def __init__(self) -> None:
        self._prompts: Dict[str, Prompt] = {}
        self._audit: List[Dict] = []

    def register(self, name: str, content: str, author: str = "ops",
                 comment: str = "初始注册") -> Prompt:
        if name in self._prompts:
            raise ValueError(f"Prompt '{name}' 已存在, 请用 update")
        p = Prompt(name, content, author, comment)
        self._prompts[name] = p
        self._audit.append({"ts": _now(), "action": "register", "name": name,
                            "version": "draft", "author": author,
                            "comment": comment})
        print(f"[prompt] 注册 {name}@draft (sha256={_sha256(content)})")
        return p

    def release(self, name: str, author: str = "ops", comment: str = "") -> str:
        """发布当前草稿为正式版本。"""
        p = self._prompts[name]
        version = p.release(author, comment)
        self._audit.append({"ts": _now(), "action": "release", "name": name,
                            "version": version, "author": author,
                            "comment": comment or "发布新版本"})
        print(f"[prompt] 发布 {name} {version} (由 draft 冻结)")
        return version

    def update(self, name: str, content: str, author: str = "ops",
               comment: str = "") -> str:
        """更新草稿, 下一版本号预览。"""
        p = self._prompts[name]
        nxt = p.update_draft(content, author, comment)
        self._audit.append({"ts": _now(), "action": "update", "name": name,
                            "version": nxt, "author": author, "comment": comment})
        print(f"[prompt] 更新 {name}@draft → {nxt}: {comment or '内容变更'}")
        return nxt

    def rollback(self, name: str, version: str, author: str = "ops") -> bool:
        p = self._prompts[name]
        if not p.rollback(version):
            print(f"[prompt] 回滚失败: {name} 没有版本 {version}")
            return False
        self._audit.append({"ts": _now(), "action": "rollback", "name": name,
                            "version": version, "author": author,
                            "comment": "回滚"})
        print(f"[prompt] 回滚 {name} → {version}")
        return True

    def render(self, name: str, **variables: str) -> str:
        """用变量渲染当前生效模板; 缺失变量直接报错(防止拼错)。"""
        content = self._prompts[name].active_content
        missing = set(re.findall(r"\{(\w+)\}", content)) - set(variables)
        if missing:
            raise KeyError(f"Prompt '{name}' 缺少变量: {sorted(missing)}")
        return content.format(**variables)

    def history(self, name: str) -> List[Dict]:
        p = self._prompts[name]
        print(f"[prompt] 版本历史: {p.name} 当前={p._current or 'draft'}")
        for v in reversed(p.versions):
            flag = "当前" if v["version"] == p._current else "可回滚"
            print(f"  {v['version']} ({flag}) {v['released_at']} by {v['author']}: "
                  f"{v['comment']} sha={v['sha256']}")
        return self._audit


def demo() -> None:
    print("=" * 60)
    print("Prompt 资产化演示: 注册/发版/渲染/回滚")
    print("=" * 60)
    pm = PromptManager()
    pm.register("summarize",
                "你是资深分析师。请对以下内容输出 3 条要点：\n{text}",
                author="alice", comment="初版")
    pm.release("summarize", author="alice", comment="评审通过")
    print()
    print("--- 渲染 v1.0 ---")
    print(pm.render("summarize", text="本月营收增长20%"))
    print()
    pm.update("summarize",
              "你是资深分析师。输出 3 条要点+1 条风险：\n{text}",
              author="bob", comment="增加风险点要求")
    pm.release("summarize", author="bob", comment="评审通过")
    pm.rollback("summarize", "v1.0", author="alice")   # 线上崩了回滚
    print()
    print("--- 回滚后渲染(应回到 3 条要点版本) ---")
    print(pm.render("summarize", text="本月营收增长20%"))
    print()
    pm.history("summarize")


if __name__ == "__main__":
    demo()
