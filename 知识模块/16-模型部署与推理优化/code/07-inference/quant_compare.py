# 知识模块/16-模型部署与推理优化/code/07-inference/quant_compare.py
"""FP16 vs AWQ INT4 量化：显存占用与生成质量对比。

前置：
1. pip install transformers torch accelerate autoawq
2. 需能访问 HuggingFace（或提前下载模型到本地）
"""
import torch


def mem_used_gb():
    torch.cuda.reset_peak_memory_stats()
    return torch.cuda.max_memory_allocated() / 1024 ** 3


def load_and_test(load_fn, name, prompt="介绍一下什么是 RAG"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model, tok = load_fn()
    ids = tok(prompt, return_tensors="pt").input_ids.cuda()
    t0 = torch.cuda.Event(enable_timing=True)
    t1 = torch.cuda.Event(enable_timing=True)
    t0.record()
    out = model.generate(ids, max_new_tokens=64)
    t1.record()
    torch.cuda.synchronize()
    lat = t0.elapsed_time(t1) / 1000
    text = tok.decode(out[0], skip_special_tokens=True)
    print(f"[{name}] 显存峰值 {mem_used_gb():.1f}GB | "
          f"生成 64 token 耗时 {lat:.1f}s")
    print(f"    输出: {text[:80]}...\n")
    del model, out, tok
    torch.cuda.empty_cache()


if __name__ == "__main__":
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # FP16 原始模型
    def fp16():
        m = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-7B-Instruct", torch_dtype=torch.float16).cuda()
        t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct")
        return m, t

    load_and_test(fp16, "FP16 原始")

    # AWQ INT4（使用社区预量化版本；无网环境可先用 autoawq 自行量化）
    def awq():
        from transformers import AwqConfig
        m = AutoModelForCausalLM.from_pretrained(
            "Qwen/Qwen2.5-7B-Instruct-AWQ",
            device_map="cuda", quantization_config=AwqConfig(bits=4))
        t = AutoTokenizer.from_pretrained("Qwen/Qwen2.5-7B-Instruct-AWQ")
        return m, t

    load_and_test(awq, "AWQ INT4 量化")
