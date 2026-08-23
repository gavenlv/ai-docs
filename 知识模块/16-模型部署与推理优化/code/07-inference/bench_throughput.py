# 知识模块/16-模型部署与推理优化/code/07-inference/bench_throughput.py
"""vLLM vs transformers 吞吐对比（同一模型、同一批请求）。

前置：
1. pip install vllm transformers torch
2. 需下载 Qwen2.5-7B-Instruct（或换成你本机已有的模型）
3. 显存不够时减小 PROMPTS 数量
"""
import time

PROMPTS = ["写一篇关于春天的短文，200字"] * 50   # 50 个并发请求


def bench_vllm():
    from vllm import LLM, SamplingParams
    llm = LLM(model="Qwen/Qwen2.5-7B-Instruct", gpu_memory_utilization=0.9)
    t0 = time.time()
    outputs = llm.generate(PROMPTS, SamplingParams(max_tokens=128))
    cost = time.time() - t0
    total_tokens = sum(len(o.outputs[0].token_ids) for o in outputs)
    print(f"vLLM       : {total_tokens} tokens / {cost:.1f}s "
          f"= {total_tokens / cost:.0f} tok/s")
    del llm


def bench_hf():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(
        "Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.float16).cuda()
    tok = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
    t0 = time.time()
    total = 0
    for p in PROMPTS:
        ids = tok(p, return_tensors="pt").input_ids.cuda()
        out = model.generate(ids, max_new_tokens=128)
        total += out.shape[1] - ids.shape[1]
    cost = time.time() - t0
    print(f"transformers: {total} tokens / {cost:.1f}s "
          f"= {total / cost:.0f} tok/s")


if __name__ == "__main__":
    bench_vllm()
    bench_hf()
