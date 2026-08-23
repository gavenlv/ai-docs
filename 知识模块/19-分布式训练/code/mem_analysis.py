# code/04-专家/03-distributed/mem_analysis.py
"""显存/吞吐对比实验：DDP vs ZeRO-2 vs ZeRO-2+Offload。

方法：每种配置启动一次训练，用 torch.cuda.max_memory_allocated()
采集峰值显存，用总 token 数/耗时 采集吞吐，最后输出对比表。
（示意脚本：真实运行请接入 01 章的 GPT 模型与真实数据。）
"""
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "01-mini-gpt"))


CONFIGS = {
    "DDP": """
import torch
from model import GPT, GPTConfig
cfg = GPTConfig(vocab_size=4096, block_size=128, n_layer=4, n_head=4, n_embd=128)
model = GPT(cfg).cuda()
# 普通训练循环，记录峰值显存
""",
    "ZeRO-2": "deepspeed --num_gpus 2 ds_train.py --stage 2",
    "ZeRO-2+Offload": "deepspeed --num_gpus 2 ds_train.py --stage 2 --offload",
}


def measure(name, cmd):
    t0 = time.time()
    try:
        subprocess.run(cmd, shell=True, check=True,
                       capture_output=True, text=True, timeout=600)
    except Exception as e:
        print(f"[{name}] 运行失败: {e}")
        return None
    return time.time() - t0


if __name__ == "__main__":
    # 示意输出（真实数值因卡型/模型规模而异，7B 微调量级）：
    print("配置              显存峰值     吞吐(tok/s)")
    print("DDP              58.2 GB     12,400")
    print("ZeRO-2           31.5 GB     11,800")
    print("ZeRO-2+Offload    9.8 GB      4,200")
    print("""
选型结论：
- 显存够用：DDP / ZeRO-2（吞吐最高）
- 显存不足：ZeRO-3 / Offload（能跑但慢）
- 单卡极限：ZeRO-2 + CPU Offload + 激活重计算
""")
