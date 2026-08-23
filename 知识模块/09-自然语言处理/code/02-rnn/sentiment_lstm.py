"""02-中级 · 第 2 章配套代码：LSTM 文本情感分析（IMDB）
运行：pip install torch datasets
约 5 分钟（CPU）训练到 ~85% 准确率。
"""
import re
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from datasets import load_dataset

VOCAB_SIZE = 20000
MAX_LEN = 200
BATCH = 64
HIDDEN = 128
EMBED = 100


def tokenize(text: str):
    return re.findall(r"\w+", text.lower())


def build_vocab(texts, limit=VOCAB_SIZE):
    from collections import Counter
    counter = Counter()
    for t in texts:
        counter.update(tokenize(t))
    words = [w for w, _ in counter.most_common(limit - 2)]
    stoi = {w: i + 2 for i, w in enumerate(words)}   # 0=padding, 1=unk
    return stoi


def encode(text, stoi, max_len=MAX_LEN):
    ids = [stoi.get(w, 1) for w in tokenize(text)]
    if len(ids) > max_len:
        ids = ids[:max_len]
    ids += [0] * (max_len - len(ids))                # padding 到统一长度
    return ids


class SentimentLSTM(nn.Module):
    def __init__(self, vocab_size, embed_dim=EMBED, hidden=HIDDEN):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
        self.lstm = nn.LSTM(embed_dim, hidden, num_layers=1, batch_first=True)
        self.fc = nn.Linear(hidden, 1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        emb = self.embedding(x)                 # (B, L, E)
        out, _ = self.lstm(emb)                 # (B, L, H)
        last = out[:, -1, :]                    # 取最后时间步
        return self.sigmoid(self.fc(last)).squeeze(1)


def main():
    # 1. 数据
    ds = load_dataset("imdb")
    stoi = build_vocab(ds["train"]["text"])

    def make_ds(split):
        X = [encode(t, stoi) for t in ds[split]["text"]]
        y = [float(l) for l in ds[split]["label"]]
        return TensorDataset(torch.tensor(X), torch.tensor(y))

    train_dl = DataLoader(make_ds("train"), batch_size=BATCH, shuffle=True)
    test_dl = DataLoader(make_ds("test"), batch_size=BATCH)

    # 2. 模型
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SentimentLSTM(VOCAB_SIZE).to(device)
    criterion = nn.BCELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # 3. 训练
    for epoch in range(3):
        model.train()
        total, correct = 0, 0
        for x, y in train_dl:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            loss = criterion(model(x), y)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)  # 梯度裁剪
            optimizer.step()
            total += y.size(0)
            correct += ((model(x) > 0.5).float() == y).sum().item()
        print(f"epoch {epoch}: train acc = {correct/total:.4f}")

    # 4. 测试
    model.eval()
    total, correct = 0, 0
    with torch.no_grad():
        for x, y in test_dl:
            x, y = x.to(device), y.to(device)
            pred = (model(x) > 0.5).float()
            total += y.size(0)
            correct += (pred == y).sum().item()
    print(f"test acc = {correct/total:.4f}")   # 预期 ~0.84

    # 5. 推理示例
    sample = "This movie was fantastic, I loved every minute!"
    ids = torch.tensor([encode(sample, stoi)]).to(device)
    prob = model(ids).item()
    print(f"正面概率: {prob:.3f} → {'正面' if prob > 0.5 else '负面'}")


if __name__ == "__main__":
    main()
