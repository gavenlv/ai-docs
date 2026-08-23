# 专题/AI-Agent开发专题/code/03-agent-loop/interrupt_demo.py
"""人工接管（interrupt）演示：『发送前确认』节点。

核心思想：在不可逆/高风险操作（发邮件、扣款、删数据）执行前暂停，
把控制权交还人工：确认 → 继续；取消 → 中止。

本文件不依赖 LLM / API Key，可完全离线运行：
    python interrupt_demo.py
    python interrupt_demo.py --auto-approve     # 自动批准（CI / 演示跳过确认）
    python interrupt_demo.py --reject           # 模拟人工拒绝

两种实现方式都演示：
1. 简单版：节点内 input() 直接询问（实现最直观）；
2. 状态机版：抛 InterruptError 让上层把状态机切到 Interrupted，决策后恢复/取消
   （与 3.2 state_machine.py 集成，适合长任务、可断点续跑）。
"""
import sys
import time

# ---------------------------------------------------------------- 领域动作

def _draft_message():
    """模拟上一节点（如 LLM 生成）产出的待发送内容。"""
    return {
        "recipient": "zhangsan@example.com",
        "subject": "【周报】本周进展同步",
        "body": "本周完成：1) ReAct 循环；2) 状态机；3) 人工接管演示。下周计划：Codebase Agent。",
    }


def send_message(msg: dict) -> None:
    """模拟真正发送邮件（真实场景：调 SMTP / 企业 IM API）。"""
    print(f"\n[发送成功] 收件人={msg['recipient']} 主题={msg['subject']}")


# ---------------------------------------------------------------- 方式一：节点内直接确认

def confirm_send_inline(msg: dict, auto: bool = False, reject: bool = False) -> bool:
    """『发送前确认』节点：打印预览 → 人工输入 y/n → 返回是否继续。"""
    print("\n========== 发送前确认（方式一：节点内 input 询问） ==========")
    print(f"收件人: {msg['recipient']}")
    print(f"主题:   {msg['subject']}")
    print(f"正文:\n{msg['body']}")
    print("=" * 50)
    if auto:
        print("[--auto-approve] 自动批准")
        return True
    if reject:
        print("[--reject] 模拟人工拒绝")
        return False
    choice = input("确认发送？(y=发送 / n=取消): ").strip().lower()
    return choice in ("y", "yes", "确认")


def run_inline_workflow(auto: bool = False, reject: bool = False) -> str:
    """方式一完整流程：生成 → 预览确认 → 发送/取消。"""
    msg = _draft_message()
    if confirm_send_inline(msg, auto=auto, reject=reject):
        send_message(msg)
        return "已发送"
    print("\n[已取消] 邮件未发送（内容已丢弃）")
    return "已取消"


# ---------------------------------------------------------------- 方式二：interrupt 异常 + 状态机

class InterruptError(Exception):
    """中断信号：执行流在此暂停，由上层转交人工决策。"""

    def __init__(self, reason: str, payload: dict):
        super().__init__(reason)
        self.reason = reason
        self.payload = payload


def interrupt(reason: str, payload: dict) -> None:
    """在副作用执行前调用：抛 InterruptError 暂停执行流，等待人工决策。"""
    raise InterruptError(reason, payload)


def send_with_interrupt(msg: dict) -> None:
    """发送动作前置 interrupt：真正发送前强制暂停（不可绕过）。"""
    interrupt("发送邮件是不可逆操作，需要人工审批", {"msg": msg})
    # 只有人工确认后才会执行到这里
    send_message(msg)


def run_state_machine_workflow(auto: bool = False, reject: bool = False) -> str:
    """方式二完整流程：模拟状态机 Running → Interrupted → Resume/Cancel → Done。

    说明：这里用 try/except 模拟『状态机 trigger("interrupt")』；
    真实集成时直接调用 state_machine.trigger("interrupt") / trigger("resume")。
    """
    from state_machine import StateMachine

    sm = StateMachine()
    sm.trigger("start", task="send-email")
    try:
        send_with_interrupt(_draft_message())
        sm.trigger("complete")
        return "已发送"
    except InterruptError as e:
        print(f"\n[INTERRUPT] 原因：{e.reason}")
        print(f"[INTERRUPT] 待审内容预览：{e.payload['msg']['subject']}")
        sm.trigger("interrupt", reason=e.reason)

        if auto:
            approved = True
            print("[--auto-approve] 自动批准")
        elif reject:
            approved = False
            print("[--reject] 模拟人工拒绝")
        else:
            choice = input("批准发送？(y=批准 / n=拒绝): ").strip().lower()
            approved = choice in ("y", "yes", "批准")

        if approved:
            sm.trigger("resume", approved=True)
            send_message(e.payload["msg"])      # 人工确认后真正执行
            sm.trigger("complete")
            return "已发送"
        sm.trigger("cancel", reason="人工拒绝")
        return "已取消"


# ---------------------------------------------------------------- 入口

if __name__ == "__main__":
    auto = "--auto-approve" in sys.argv
    reject = "--reject" in sys.argv

    print("########## 演示：『发送前确认』人工接管 ##########")
    t0 = time.time()
    r1 = run_inline_workflow(auto=auto, reject=reject)
    print(f"\n>>> 方式一（节点内确认）结果：{r1}")

    t1 = time.time()
    r2 = run_state_machine_workflow(auto=auto, reject=reject)
    print(f"\n>>> 方式二（interrupt + 状态机）结果：{r2}")
    print(f"\n总耗时 {time.time() - t0:.1f}s（其中等待人工输入的时间不产生任何 Token 消耗）")
