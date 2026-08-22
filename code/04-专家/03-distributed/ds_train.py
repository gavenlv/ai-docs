# code/04-专家/03-distributed/ds_train.py
"""DeepSpeed ZeRO 多卡微调入口。

前置：pip install deepspeed
运行：deepspeed --num_gpus 4 ds_train.py
"""
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "01-mini-gpt"))
from model import GPT, GPTConfig  # noqa: E402


def build_dummy_loader(batch_size, block_size, vocab_size, device, steps=100):
    """占位数据加载器：真实项目替换为你的 DataLoader。"""
    import torch
    for _ in range(steps):
        x = torch.randint(0, vocab_size, (batch_size, block_size),
                          device=device)
        y = torch.randint(0, vocab_size, (batch_size, block_size),
                          device=device)
        yield x, y


def main():
    import torch
    import deepspeed

    cfg = GPTConfig(vocab_size=4096, block_size=128,
                    n_layer=4, n_head=4, n_embd=128)
    model = GPT(cfg)

    ds_model, opt, _, _ = deepspeed.initialize(
        model=model,
        model_parameters=model.parameters(),
        config="ds_config.json",
    )

    loader = build_dummy_loader(16, cfg.block_size, cfg.vocab_size,
                                ds_model.device)
    for step, (x, y) in enumerate(loader):
        loss = ds_model(x, y)[1]
        ds_model.backward(loss)      # 自动混合精度 + 梯度裁剪
        ds_model.step()              # ZeRO 自动分片更新
        if step % 10 == 0:
            print(f"step {step}: loss {loss.item():.3f}")

    # 保存（DeepSpeed 全量 checkpoint：模型+优化器+分片状态）
    ds_model.save_checkpoint("ckpt_ds")


if __name__ == "__main__":
    main()
