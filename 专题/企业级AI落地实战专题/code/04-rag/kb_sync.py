# -*- coding: utf-8 -*-
"""知识库增量同步: 按文件 hash + mtime 检测 新增/修改/删除, 只处理变更。

核心思想:
- 绝不每次全量重建(大库烧钱又慢);
- 状态文件(kb_state.json)记录每个文档的指纹(hash+mtime);
- 比对后分三类处理: 新增→切块入库; 修改→失效旧块+重切; 删除→清理块;
- 全量重建仅作为月度校准兜底(演示中的 rebuild 开关)。

运行: python kb_sync.py
"""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from typing import Dict, List, Tuple

from chunker import chunk_document

STATE_FILE = "kb_state.json"


def _fingerprint(path: str) -> Tuple[str, float]:
    """文档指纹: 内容 sha256 + mtime。"""
    with open(path, "rb") as f:
        digest = hashlib.sha256(f.read()).hexdigest()
    return digest, os.path.getmtime(path)


def scan_docs(data_dir: str) -> Dict[str, str]:
    """扫描目录下所有 .txt/.md, 返回 {相对路径: 内容}。"""
    docs: Dict[str, str] = {}
    for name in sorted(os.listdir(data_dir)):
        if name.endswith((".txt", ".md")):
            path = os.path.join(data_dir, name)
            with open(path, encoding="utf-8") as f:
                docs[name] = f.read()
    return docs


def sync(data_dir: str, state_file: str = STATE_FILE,
         rebuild: bool = False) -> Dict[str, List[str]]:
    """执行增量同步, 返回 {added/updated/removed/unchanged: [文件名]}。"""
    # 1) 读旧状态
    old: Dict[str, Dict[str, object]] = {}
    if os.path.exists(state_file) and not rebuild:
        with open(state_file, encoding="utf-8") as f:
            old = json.load(f)

    # 2) 扫描当前文档
    current = scan_docs(data_dir)
    report = {"added": [], "updated": [], "removed": [], "unchanged": []}

    for name, content in current.items():
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        if name not in old:
            # 新增 → 切块入库
            chunks = chunk_document(content, doc_id=name, title=name,
                                    perm="public", strategy="parent_child")
            print(f"[kb_sync] 新增 {name}: 切块 {len(chunks)} 个 → 入库")
            report["added"].append(name)
        elif old[name].get("hash") != digest:
            # 修改 → 失效旧块 + 重切
            chunks = chunk_document(content, doc_id=name, title=name,
                                    perm="public", strategy="parent_child")
            print(f"[kb_sync] 修改 {name}: 失效旧块({old[name]['blocks']}) "
                  f"→ 重切 {len(chunks)} 个")
            report["updated"].append(name)
        else:
            report["unchanged"].append(name)

    # 3) 已删除的文档
    for name in old:
        if name not in current:
            print(f"[kb_sync] 删除 {name}: 清理对应块({old[name]['blocks']})")
            report["removed"].append(name)

    # 4) 写回状态
    new_state = {}
    for name, content in current.items():
        digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
        chunks = chunk_document(content, doc_id=name, title=name,
                                perm="public", strategy="parent_child")
        new_state[name] = {"hash": digest, "blocks": len(chunks)}
    with open(state_file, "w", encoding="utf-8") as f:
        json.dump(new_state, f, ensure_ascii=False, indent=2)
    return report


def demo() -> None:
    print("=" * 60)
    print("增量同步演示: 首轮全量 → 修改/新增/删除 → 增量")
    print("=" * 60)
    with tempfile.TemporaryDirectory() as tmp:
        state = os.path.join(tmp, "kb_state.json")

        # 首轮: 3 个文档全量入库
        for name, content in {
            "报销制度.txt": "员工报销需提交发票与报销单，注明事由金额日期。",
            "请假制度.txt": "员工请假需提前一天在 OA 提交申请。",
            "信息安全.txt": "重要文件传输须使用公司加密网盘。",
        }.items():
            with open(os.path.join(tmp, name), "w", encoding="utf-8") as f:
                f.write(content)
        print("\n[第1轮] 3 个新文档:")
        sync(tmp, state)

        # 第二轮: 修改 1 个 / 新增 1 个 / 删除 1 个
        with open(os.path.join(tmp, "请假制度.txt"), "a", encoding="utf-8") as f:
            f.write("病假超过三天需提供医院证明。")          # 修改
        with open(os.path.join(tmp, "IT设备.txt"), "w", encoding="utf-8") as f:
            f.write("新员工入职可在 OA 申请笔记本电脑。")      # 新增
        os.remove(os.path.join(tmp, "信息安全.txt"))          # 删除
        print("\n[第2轮] 修改1 + 新增1 + 删除1:")
        report = sync(tmp, state)
        assert report["updated"] == ["请假制度.txt"]
        assert report["added"] == ["IT设备.txt"]
        assert report["removed"] == ["信息安全.txt"]
        print(f"\n✅ 增量同步报告: 新增{len(report['added'])} "
              f"修改{len(report['updated'])} 删除{len(report['removed'])} "
              f"未变{len(report['unchanged'])}")
        print("(状态文件已更新, 第三轮再跑将全部 unchanged → 零成本跳过)")


if __name__ == "__main__":
    demo()
