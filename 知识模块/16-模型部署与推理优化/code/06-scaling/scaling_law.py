# 知识模块/16-模型部署与推理优化/code/06-scaling/scaling_law.py
"""缩放定律小实验：扫描 (参数量, 数据量) 组合，观察 val loss 的幂律下降。

预期：双 log 坐标下 loss 随数据量呈近似直线；参数与数据同步放大下降更快。
复用 01 章 mini GPT。
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "01-mini-gpt"))

import torch  # noqa: E402
from model import GPT, GPTConfig  # noqa: E402

BLOCK_SIZE, BATCH_SIZE = 128, 32
LR, STEPS = 3e-4, 800
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def train_and_eval(n_layer, data_frac, corpus):
    data = torch.load(corpus, map_location="cpu")  # 预切分的长张量
    n = int(len(data) * data_frac)
    train_data = data[:int(0.9 * n)]
    val_data = data[int(0.9 * n):n]
    cfg = GPTConfig(vocab_size=len(torch.unique(data)), block_size=BLOCK_SIZE,
                    n_layer=n_layer, n_head=4, n_embd=128)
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

    for step in range(STEPS):
        ix = torch.randint(len(train_data) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([train_data[i:i + BLOCK_SIZE] for i in ix]).to(DEVICE)
        y = torch.stack([train_data[i + 1:i + BLOCK_SIZE + 1] for i in ix]).to(DEVICE)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
    return val_loss()


if __name__ == "__main__":
    results = []
    for n_layer in [1, 2, 4]:                  # 参数维度
        for data_frac in [0.25, 0.5, 1.0]:     # 数据维度
            l = train_and_eval(n_layer, data_frac, "corpus.pt")
            results.append((n_layer, data_frac, l))
            print(f"n_layer={n_layer} data_frac={data_frac}: loss={l:.3f}")

    # 用 matplotlib 画 log-log 曲线验证幂律：
    #   x=参数量/数据量, y=loss → 双 log 近似直线
    print("\n结果表:", results)
    print("观察: 参数量与数据量同步放大时 loss 下降最快 (Chinchilla 精神)")
