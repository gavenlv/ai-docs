# 专题/AI-Agent开发专题/code/03-agent-loop/state_machine.py
"""状态机驱动的 Agent 骨架：状态定义、迁移函数、JSON 持久化、断点恢复。

本文件不依赖 LLM / API Key，可完全离线运行：
    python state_machine.py
    python state_machine.py --resume state.json    # 从断点恢复演示

状态集：Idle / Running / Waiting / Interrupted / Done / Error
事件集：start / step / wait / resume / interrupt / cancel / complete / fail / retry / reset
"""
import json
import sys
import time
from datetime import datetime
from pathlib import Path

# ---------------------------------------------------------------- 状态机定义

STATES = ("Idle", "Running", "Waiting", "Interrupted", "Done", "Error")

# 迁移表： (当前状态, 事件) -> 目标状态
TRANSITIONS = {
    ("Idle", "start"): "Running",
    ("Running", "step"): "Running",        # 内部步进，仍在运行
    ("Running", "wait"): "Waiting",        # 等待外部/人工输入
    ("Running", "interrupt"): "Interrupted",  # 人工接管：暂停
    ("Running", "complete"): "Done",
    ("Running", "fail"): "Error",
    ("Waiting", "resume"): "Running",      # 拿到输入继续
    ("Waiting", "interrupt"): "Interrupted",
    ("Interrupted", "resume"): "Running",  # 人工确认后恢复
    ("Interrupted", "cancel"): "Idle",     # 人工取消任务
    ("Error", "retry"): "Running",
    ("Error", "reset"): "Idle",
    ("Done", "reset"): "Idle",
    ("Idle", "reset"): "Idle",
}


class StateMachine:
    """最小状态机：校验迁移合法性 + 记录历史 + JSON 持久化/恢复。"""

    def __init__(self, state="Idle", context=None):
        if state not in STATES:
            raise ValueError(f"非法状态: {state}")
        self.state = state
        self.context = context or {}       # 任务上下文（进度、中间结果）
        self.history = []                  # [(时间, 事件, 旧状态, 新状态)]

    # ------------------------------------------------------------ 迁移
    def trigger(self, event: str, **payload) -> str:
        """触发事件；非法迁移直接抛错（宁可失败也不静默跳状态）。"""
        key = (self.state, event)
        if key not in TRANSITIONS:
            raise InvalidTransition(
                f"非法迁移: {self.state} --{event}--> ?（合法事件见 TRANSITIONS）")
        old = self.state
        self.state = TRANSITIONS[key]
        self.context.update(payload)       # 事件可携带载荷（如断点信息）
        self.history.append({
            "time": datetime.now().isoformat(timespec="seconds"),
            "event": event, "from": old, "to": self.state,
        })
        print(f"[迁移] {old:11s} --{event:9s}--> {self.state}")
        return self.state

    def is_final(self) -> bool:
        """是否已进入终态（Done/Error）。"""
        return self.state in ("Done", "Error")

    # ------------------------------------------------------------ 持久化
    def persist(self, path: str | Path = "state.json") -> Path:
        """把状态 + 上下文 + 历史序列化到 JSON（等价于写入 Redis/PG 的落盘版）。"""
        path = Path(path)
        data = {
            "state": self.state,
            "context": self.context,
            "history": self.history,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
        }
        path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[持久化] 已保存到 {path}（当前状态: {self.state}）")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "StateMachine":
        """从 JSON 恢复状态机（崩溃重启后调用，实现断点续跑）。"""
        path = Path(path)
        data = json.loads(path.read_text(encoding="utf-8"))
        sm = cls(state=data["state"], context=data["context"])
        sm.history = data["history"]
        print(f"[恢复] 从 {path} 恢复，状态: {sm.state}，上下文: {sm.context}")
        return sm


class InvalidTransition(Exception):
    """非法状态迁移异常。"""


# ---------------------------------------------------------------- 演示

def _simulate_task(sm: StateMachine, steps: int = 3, persist_at: str = "state.json"):
    """模拟一个多步 Agent 任务，跑到中断点并落盘。"""
    sm.trigger("start", task="demo-task")
    for i in range(1, steps + 1):
        time.sleep(0.3)
        sm.trigger("step", step=i, progress=f"{i}/{steps}")
        print(f"  -> 执行第 {i} 步完成，进度 {i}/{steps}")
    sm.trigger("interrupt", reason="需要人工审批")
    sm.persist(persist_at)


def demo_lifecycle():
    """演示一：完整生命周期（不含持久化中断）。"""
    print("===== 演示 1：完整生命周期 =====")
    sm = StateMachine()
    sm.trigger("start", task="demo-task")
    sm.trigger("step", step=1)
    sm.trigger("wait", reason="等待用户输入")
    sm.trigger("resume", input="ok")
    sm.trigger("step", step=2)
    sm.trigger("interrupt", reason="需要人工确认")
    sm.trigger("resume", approved=True)
    sm.trigger("complete")
    print(f"终态: {sm.state}")
    try:
        sm.trigger("step")   # 非法迁移演示
    except InvalidTransition as e:
        print(f"[异常拦截] {e}")


def demo_resume(persist_path: str = "state.json"):
    """演示二：模拟任务中断 → 崩溃 → 重启恢复 → 继续到完成。"""
    print("\n===== 演示 2：中断 → 崩溃 → 断点恢复 =====")
    sm = StateMachine()
    _simulate_task(sm, steps=2, persist_at=persist_path)

    print("\n---（模拟进程崩溃 / 重启，重新加载状态机）---")
    sm2 = StateMachine.load(persist_path)          # 从 JSON 恢复
    print(f"恢复进度: {sm2.context.get('progress')}")

    sm2.trigger("resume", approved=True)           # 人工审批通过，继续
    sm2.trigger("step", step=3, progress="3/3")
    sm2.trigger("complete")
    print(f"终态: {sm2.state}，完整历史 {len(sm2.history)} 步")
    return persist_path


if __name__ == "__main__":
    # 命令行传 --resume <path>：直接演示从断点恢复（可配合断点文件使用）
    if "--resume" in sys.argv:
        path = sys.argv[sys.argv.index("--resume") + 1]
        sm = StateMachine.load(path)
        sm.trigger("resume", approved=True)
        sm.trigger("step", step=sm.context.get("step", 0) + 1)
        sm.trigger("complete")
    else:
        demo_lifecycle()
        demo_resume()
