# LoRA 复现实验（配套 04-专家/08 章）

> 复现论文：LoRA: Low-Rank Adaptation of Large Language Models (Hu et al., ICLR 2022)
> 复现原则：**先 1:1 复刻，再谈改进**（环境/数据/超参/评估四锁死）

## 文件说明
- `reproduce_lora.py`：LoRA 核心层最小实现 + 零初始化验证
- `read_paper_template.md`：三遍法阅读模板
- `paper_template.md`：技术报告写作模板
- `radar.md`：前沿追踪雷达表（每周更新）

## 复现步骤
1. 用 `reproduce_lora.py` 理解 LoRA 核心机制（单机可跑，无需 GPU）
2. 在真实模型上复现：`pip install peft transformers`，用 PEFT 加载 LoRA 微调一个 8B 模型（参照 03-高级/02 章流程）
3. 跑消融：把 B 零初始化改为非零 → 观察训练是否崩溃，理解"为什么 B 必须为零"
4. 写复现报告（用 `paper_template.md`），表格对比：论文 vs 我的复现

## 环境锁死示例
```bash
conda create -n lora-repro python=3.10 -y
conda activate lora-repro
pip install torch==2.1.0 transformers==4.38.0 peft==0.9.0 datasets==2.16.0
pip freeze > requirements.lock   # 记录精确版本
```
