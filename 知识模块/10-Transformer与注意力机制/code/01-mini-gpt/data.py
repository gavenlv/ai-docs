# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/data.py
"""字符级 tokenizer + 数据切分（教学用；生产用 BPE，见 02 章）。"""
import torch


def build_vocab(text: str):
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return stoi, itos


def encode(text, stoi):
    return [stoi[c] for c in text]


def decode(ids, itos):
    return "".join(itos[i] for i in ids)


def load_data(path, block_size, batch_size, split=0.9, seed=1337):
    """读取文本 -> tokenize -> train/val 切分 -> 张量。"""
    torch.manual_seed(seed)
    with open(path, encoding="utf-8") as f:
        text = f.read()
    stoi, itos = build_vocab(text)
    data = torch.tensor(encode(text, stoi), dtype=torch.long)
    n = int(split * len(data))
    train_data, val_data = data[:n], data[n:]
    return train_data, val_data, stoi, itos, block_size, batch_size
