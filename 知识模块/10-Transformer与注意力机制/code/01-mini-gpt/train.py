# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/train.py
"""训练 mini GPT：warmup + cosine 学习率 + 梯度裁剪 + train/val 监控。

运行：python train.py <语料.txt>（无参时用莎士比亚样例或任意文本）
预期：初始 loss ≈ ln(vocab_size) ~4.2；2000 步后降到 ~1.5 以下。
"""
import sys
import torch

from data import load_data
from model import GPT, GPTConfig

# ---------- 超参 ----------
BLOCK_SIZE = 128
BATCH_SIZE = 32
N_LAYER, N_HEAD, N_EMBD = 4, 4, 128
LR, MAX_STEPS, WARMUP = 3e-4, 3000, 200
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def lr_at(step):
    if step < WARMUP:
        return LR * step / WARMUP
    p = (step - WARMUP) / (MAX_STEPS - WARMUP)
    return LR * 0.1 + 0.5 * (LR - LR * 0.1) * (1 + torch.cos(torch.tensor(p * 3.14159)))


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "shakespeare.txt"
    train_data, val_data, stoi, itos, _, _ = load_data(
        path, BLOCK_SIZE, BATCH_SIZE)

    cfg = GPTConfig(vocab_size=len(stoi), block_size=BLOCK_SIZE,
                    n_layer=N_LAYER, n_head=N_HEAD, n_embd=N_EMBD)
    model = GPT(cfg).to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=0.1)
    print(f"模型参数量: {sum(p.numel() for p in model.parameters()) / 1e6:.2f}M")

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        out = {}
        for split, data in [("train", train_data), ("val", val_data)]:
            losses = []
            for _ in range(20):
                ix = torch.randint(len(data) - BLOCK_SIZE, (BATCH_SIZE,))
                x = torch.stack([data[i:i + BLOCK_SIZE] for i in ix]).to(DEVICE)
                y = torch.stack([data[i + 1:i + BLOCK_SIZE + 1] for i in ix]).to(DEVICE)
                _, loss = model(x, y)
                losses.append(loss.item())
            out[split] = sum(losses) / len(losses)
        model.train()
        return out

    for step in range(MAX_STEPS):
        ix = torch.randint(len(train_data) - BLOCK_SIZE, (BATCH_SIZE,))
        x = torch.stack([train_data[i:i + BLOCK_SIZE] for i in ix]).to(DEVICE)
        y = torch.stack([train_data[i + 1:i + BLOCK_SIZE + 1] for i in ix]).to(DEVICE)
        _, loss = model(x, y)
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)  # 保险丝
        for g in opt.param_groups:
            g["lr"] = lr_at(step)
        opt.step()

        if step % 500 == 0:
            m = estimate_loss()
            print(f"step {step:4d} | train {m['train']:.3f} | val {m['val']:.3f} | "
                  f"lr {lr_at(step):.2e}")

    torch.save(model.state_dict(), "checkpoint.pt")
    print("已保存 checkpoint.pt")


if __name__ == "__main__":
    main()
