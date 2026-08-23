# 知识模块/18-模型预训练与数据工程/code/train_tokenizer.py
"""训练自己的 BPE tokenizer（byte 级，中文友好）。

前置：pip install tokenizers
运行：python train_tokenizer.py <语料1.txt> [语料2.txt ...]
"""
import sys

from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.trainers import BpeTrainer


def main():
    files = sys.argv[1:] or ["data/zh_corpus.txt", "data/en_corpus.txt"]

    tokenizer = Tokenizer(BPE())
    tokenizer.pre_tokenizer = ByteLevel()

    trainer = BpeTrainer(
        vocab_size=16_000,
        min_frequency=2,
        special_tokens=["<s>", "</s>", "<unk>", "<pad>", "<|endoftext|>"],
    )

    tokenizer.train(files, trainer)
    tokenizer.save("my_bpe.json")
    print("已保存 my_bpe.json")

    # 验证：观察高频词是否被合并成单个 token
    for text in ["人工智能改变世界", "深度学习是机器学习的一个分支", "the quick brown fox jumps over the lazy dog"]:
        enc = tokenizer.encode(text)
        print(f"\n原文: {text}")
        print(f"tokens: {enc.tokens}")
        print(f"ids: {enc.ids}")


if __name__ == "__main__":
    main()
