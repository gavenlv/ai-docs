# 知识模块/18-模型预训练与数据工程/code/pretrain_small.py
"""小规模预训练对比实验：原始语料 vs 去重清洗语料。

目标：在小规模下（10M~100M 参数、单卡 1~3 小时）复现
"数据质量 > 数据量"的趋势（val loss 对比）。
运行前：准备两份语料目录 raw/ 与 cleaned/（已去重清洗），
并用 01 章的 GPT 模型类。
"""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "01-mini-gpt"))
from data import load_data  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

BLOCK_SIZE, BATCH_SIZE = 128, 32
N_LAYER, N_HEAD, N_EMBD = 4, 4, 128
LR, MAX_STEPS = 3e-4, 1500
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_on(corpus_path, tag):
    """在指定语料上训练并返回 val loss 序列。"""
    train_data, val_data, stoi, itos, _, _ = load_data(
        corpus_path, BLOCK_SIZE, BATCH_SIZE)
    cfg = GPTConfig(vocab_size=len(stoi), block_size=BLOCK_SIZE,
                    n_layer=N_LAYER, n_head=N_HEAD, n_embd=N_EMBD)
    model = GPT(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)

    @torch.no_grad()
    def val_loss():
        model.eval()
        losses = []
        for _ in range(20):
            ix = torch.randint(len(val_data) - BLOCK_SIZE, (BATCH_SIZE,))
            x = torch.stack([val_data[i:i + BLOCK_SIZE] for i in ix]).to(DEVICE)
            y = torch.stack([val_data[i + 1:i + BLOCK_SIZE + 1] for i in ix]).to(DEVICE)
            _, loss = model(x, y)
            losses.append(loss.item())
        model.train()
        return sum(losses) / len(losses)

    print(f"=== {tag} 开始训练（语料 {corpus_path}）===")
    for step in range(MAX_STEPS):
        ix = torch.randint(len(train_data) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([train_data[i:i + BLOCK_SIZE] for i in ix]).to(DEVICE)
        y = torch.stack([train_data[i + 1:i + BLOCK_SIZE + 1] for i in ix]).to(DEVICE)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    final = val_loss()
    print(f"{tag} 最终 val loss: {final:.3f}")
    return final


if __name__ == "__main__":
    t0 = time.time()
    v_raw = train_on("data/raw_corpus.txt", "原始语料")
    v_clean = train_on("data/cleaned_corpus.txt", "去重清洗语料")
    print(f"\n结论: 原始 {v_raw:.3f} vs 清洗 {v_clean:.3f} "
          f"({time.time() - t0:.0f}s)")
    print("预期: cleaned 的 val loss 更低 —— 数据质量 > 数据量")
