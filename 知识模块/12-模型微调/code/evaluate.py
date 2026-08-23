# code/03-高级/02-finetune-adv/evaluate.py
"""微调评测骨架：领域任务集 + 通用能力集 双维度对比。

对比三组：基座 / 全参 / LoRA，输出表格。
生产级建议改用 LLM-as-a-Judge 打质量分（见 05 章）。
"""
import json
import os

# ---------- 领域任务集（人工标注答案 + 关键词） ----------
EVAL_SET = [
    {"prompt": "用户：我想把套餐从 59 改成 99",
     "expect": "确认改套餐意图",
     "keywords": ["改套餐", "确认"]},
    {"prompt": "用户：我这个月话费怎么这么多",
     "expect": "查询账单并解释",
     "keywords": ["账单", "查询"]},
    {"prompt": "用户：网速太慢了我要投诉",
     "expect": "安抚并处理投诉",
     "keywords": ["投诉", "处理"]},
    # ... 生产至少 50+ 条，覆盖业务全场景
]

# ---------- 通用能力集（退化检测，防灾难性遗忘） ----------
GENERIC_SET = [
    {"prompt": "3.5 + 2.5 等于多少？", "keywords": ["6"]},
    {"prompt": "'苹果'用英语怎么说？", "keywords": ["apple"]},
    # ... 可引入 MMLU 子集 / 中文常识题
]


def call_model(model_path, prompt):
    """加载模型并推理（示意）：实际用 transformers/vLLM 调用。"""
    # from vllm import LLM, SamplingParams
    # llm = LLM(model=model_path)
    # return llm.generate([prompt], SamplingParams(max_tokens=128))[0].outputs[0].text
    return ""  # 占位：接入真实模型后返回生成文本


def evaluate(model_path, evals):
    correct = 0
    for e in evals:
        out = call_model(model_path, e["prompt"])
        ok = all(k in out for k in e["keywords"])
        correct += ok
        print(f"{'✓' if ok else '✗'} {e['prompt']} -> {out[:50]}")
    return correct / len(evals)


if __name__ == "__main__":
    for name, path in [("基座", os.getenv("BASE_MODEL", "base")),
                       ("全参", os.getenv("FULL_MODEL", "full")),
                       ("LoRA", os.getenv("LORA_MODEL", "lora"))]:
        d = evaluate(path, EVAL_SET)
        g = evaluate(path, GENERIC_SET)
        print(f"{name:6s} 领域 {d:.0%} | 通用 {g:.0%}")
