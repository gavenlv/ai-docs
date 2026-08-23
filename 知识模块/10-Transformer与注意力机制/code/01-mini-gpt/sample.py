# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/sample.py
"""用训练好的 checkpoint 采样生成，对比不同 temperature / top-k / top-p。"""
import sys
import torch

from data import encode, decode, load_data
from model import GPT, GPTConfig


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "shakespeare.txt"
    _, _, stoi, itos, _, _ = load_data(path, 128, 32)

    cfg = GPTConfig(vocab_size=len(stoi), block_size=128,
                    n_layer=4, n_head=4, n_embd=128)
    model = GPT(cfg)
    model.load_state_dict(torch.load("checkpoint.pt", map_location="cpu"))
    model.eval()

    prompt = "ROMEO:" if "ROMEO" in itos.values() else list(stoi)[:3]
    start = torch.tensor([encode("".join(prompt), stoi)])
    print(f"提示词: {prompt}\n")

    for temp in [0.5, 0.8, 1.2]:
        out = model.generate(start, 300, temperature=temp, top_k=50)
        print(f"--- temperature={temp}, top_k=50 ---")
        print(decode(out[0].tolist(), itos)[:200])
        print()


if __name__ == "__main__":
    main()
