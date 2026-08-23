# 专题/AI-Agent开发专题/code/05-multi-agent/manager_worker.py
"""Manager-Worker 多 Agent 编排。

Manager：接收大任务 -> 用模型拆解为并行子任务 -> 分发给 Worker -> 汇总结果。
Worker：专职执行单一子任务（不同角色，如文案专员 / 代码工程师）。
Agent 间通过结构化消息 TaskMessage（任务 / 结果 / 状态）通信，全程留痕。

用法：
    $env:DEEPSEEK_API_KEY = "sk-你的key"
    python manager_worker.py
"""
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional

# 复用第 01 章统一模型调用封装（多厂商 + 重试）
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "01-llm-gateway"))
from llm_client import LLMClient  # noqa: E402


@dataclass
class TaskMessage:
    """Agent 间传递的结构化消息：任务/结果/状态。"""

    task_id: str
    description: str
    worker: str = ""
    status: str = "pending"        # pending / running / done / failed
    result: str = ""
    usage_tokens: int = 0


class Worker:
    """专职 Worker：一个角色 + 一个模型实例。"""

    def __init__(self, name: str, role_prompt: str, llm: LLMClient):
        self.name = name
        self.role_prompt = role_prompt
        self.llm = llm

    def execute(self, task: TaskMessage) -> TaskMessage:
        task.status = "running"
        try:
            messages = [
                {"role": "system", "content": self.role_prompt},
                {"role": "user", "content": task.description},
            ]
            task.result = self.llm.chat(messages, temperature=0.4, max_tokens=512)
            task.status = "done"
        except Exception as e:    # noqa: BLE001 演示：单任务失败不拖垮整体
            task.result = f"执行失败：{e}"
            task.status = "failed"
        return task


class Manager:
    """Manager：拆任务、分配、汇总。"""

    def __init__(self, llm: LLMClient, workers: List[Worker]):
        self.llm = llm
        self.workers = {w.name: w for w in workers}

    def decompose(self, task_desc: str) -> List[str]:
        """用模型把大任务拆成 2~4 个可并行执行的子任务（JSON 数组输出）。"""
        prompt = (
            "你是任务拆解器。把用户任务拆成 2~4 个可并行执行的子任务，"
            "每个子任务一句话。只输出 JSON，格式："
            '{"subtasks": ["子任务1", "子任务2"]}\n'
            f"任务：{task_desc}"
        )
        for attempt in range(3):
            content = self.llm.chat(
                [{"role": "user", "content": prompt}],
                temperature=0,
                response_format={"type": "json_object"},
            )
            try:
                data = json.loads(content)
                items = [str(x) for x in data.get("subtasks", [])][:4]
                if items:
                    return items
            except json.JSONDecodeError as e:
                print(f"[拆解重试 {attempt + 1}] {e}")
        return [task_desc]  # 兜底：拆不动就整体执行

    def _pick_worker(self, desc: str, worker_names: Optional[List[str]]) -> Worker:
        """按关键词把子任务路由给合适角色；未命中则用第一个 Worker。"""
        if worker_names:
            for name in worker_names:
                if name in self.workers:
                    return self.workers[name]
        for kw, name in (("代码", "coder"), ("函数", "coder"),
                         ("实现", "coder"), ("算法", "coder")):
            if kw in desc and name in self.workers:
                return self.workers[name]
        return self.workers[list(self.workers)[0]]

    def run(self, task_desc: str,
            worker_names: Optional[List[str]] = None) -> str:
        """完整流程：拆解 -> 分配 -> 执行 -> 汇总。"""
        subtasks = self.decompose(task_desc)
        print(f"[Manager] 拆解出 {len(subtasks)} 个子任务")

        assigned: List[TaskMessage] = []
        for i, desc in enumerate(subtasks, 1):
            worker = self._pick_worker(desc, worker_names)
            msg = TaskMessage(task_id=f"T{i}", description=desc,
                              worker=worker.name)
            assigned.append(worker.execute(msg))
            print(f"[{worker.name}] {msg.task_id} -> {msg.status}")

        parts = [
            f"### 子任务 {m.task_id}（由 {m.worker} 完成）\n"
            f"任务：{m.description}\n结果：{m.result}"
            for m in assigned
        ]
        summary_prompt = (
            "你是汇报员。请基于以下子任务结果，整理成一份连贯、"
            "面向用户的最终答案，不要逐条复述。\n\n" + "\n\n".join(parts)
        )
        summary = self.llm.chat(
            [{"role": "user", "content": summary_prompt}],
            temperature=0.3, max_tokens=1024,
        )
        print("[Manager] 汇总完成")
        return summary


def main():
    llm = LLMClient("deepseek")   # 需要 DEEPSEEK_API_KEY
    workers = [
        Worker("writer",
               "你是资深文案专员，负责撰写营销文案，语言生动、有感染力。", llm),
        Worker("coder",
               "你是资深 Python 工程师，负责编写和解释代码，输出简洁准确。", llm),
    ]
    manager = Manager(llm, workers)
    summary = manager.run("为‘智能客服 Agent’产品写一段 80 字以内的宣传文案")
    print("\n=== 最终汇总 ===")
    print(summary)


if __name__ == "__main__":
    main()
