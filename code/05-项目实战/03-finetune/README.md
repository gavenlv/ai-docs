# 项目 03 · 行业大模型微调（配套代码）

> 完整讲解见 [项目03-行业大模型微调.md](../../05-项目实战/项目03-行业大模型微调.md)
> 本节提供可运行骨架：数据工程 → SFT → DPO → 三线评测

## 目录
```
03-finetune/
├── requirements.txt
├── data/
│   ├── build_instruction.py   # 种子+LLM扩写+清洗+配比+去重
│   └── build_preference.py    # 偏好数据 chosen/rejected
├── train_sft.sh               # LLaMA-Factory SFT（LoRA）
├── train_dpo.sh               # LLaMA-Factory DPO
├── eval/
│   └── evaluate.py            # 三线评测（领域/通用/安全）
└── deploy/
    └── quantize_awq.md        # AWQ 量化 + vLLM 部署说明
```

## 快速开始（需 GPU 16G+）

```bash
# 1. 数据工程
python data/build_instruction.py   # 产出 data/train.jsonl + val.jsonl
# 2. SFT
bash train_sft.sh
# 3. DPO（在 SFT 输出上继续）
bash train_dpo.sh
# 4. 三线评测
python eval/evaluate.py --base Qwen/Qwen2.5-7B-Instruct \
  --sft output/sft_law --dpo output/dpo_law
```

## 验收对照
- 指令数据 ≥2000 条，清洗记录完整
- SFT 后领域分 +15%，MMLU 子集退化 <2%
- DPO 后偏好胜率 ≥60% 且领域分不回退
- 红线拒答率 100%
