# 项目 06 · 从零训练小模型（配套代码）

> 完整讲解见 [项目06-从零训练小模型.md](../../05-项目实战/项目06-从零训练小模型.md)
> 本节提供全流程流水线脚本。模型实现基于 nanoGPT 改造（专家 01 章配套）。

## 目录
```
06-train-from-scratch/
├── requirements.txt
├── data/
│   └── clean.py            # 清洗：去HTML/去重(MinHash)/质量过滤
├── tokenizer/
│   └── train_bpe.py        # 中文 BPE 训练（词表 16k）
├── train.py                # nanoGPT 改造：Pre-LN/GELU/warmup+cosine/梯度裁剪
├── configs/
│   ├── train_100m.py
│   └── train_300m.py       # 默认规模（单卡可训）
├── align/
│   ├── sft.py              # 指令数据微调（lr 小 1~2 个数量级）
│   └── dpo.py              # 偏好对齐
├── eval/
│   ├── perplexity.py       # 困惑度（含量化前后对比）
│   └── sample.py           # 采样质量检查
└── deploy/
    └── vllm_serve.md       # AWQ 量化 + vLLM 服务 + 注册进中台
```

## 快速开始（建议先跑过拟合小实验验证代码）

```bash
# 0. 过拟合小实验（黄金验证法）：1 个 batch 反复训应过拟合
python train.py configs/train_100m.py --overfit_debug

# 1. 数据工程
python data/clean.py --input raw/ --output data/train.txt
# 2. Tokenizer
python tokenizer/train_bpe.py --corpus data/train.txt --vocab 16000
# 3. 预训练（单卡；多卡加 torchrun --nproc_per_node=4）
python train.py configs/train_300m.py
# 4. 对齐
python align/sft.py --ckpt out/300m --data align/data_sft.jsonl
python align/dpo.py --ckpt out/300m-sft --data align/data_dpo.jsonl
# 5. 评估 + 部署
python eval/perplexity.py --ckpt out/300m-dpo
python deploy/vllm_serve.md   # 按说明量化部署
```

## 验收对照
- 过拟合小实验通过（代码正确性证明）
- loss 曲线收敛，采样通顺
- 缩放实验：100M vs 300M loss 单调下降
- SFT 任务完成率 + DPO 胜率 + 红线拒答率有记录
- 量化后困惑度损失 <2%

## 踩坑速查
| 症状 | 排查 |
|------|------|
| loss 不降 | 先过拟合小实验定位代码 → 查数据 shuffle/配比 → 查 lr/warmup |
| 中文乱码 | 换自训中文 BPE（勿用英文分词器） |
| SFT 后崩 | 对齐 lr 降到 5e-6 量级 |
| 训练爆掉 | 梯度裁剪 1.0 + 调低 lr + 加长 warmup |
