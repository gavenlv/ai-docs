# LoRA 核心层最小实现（纯 PyTorch）
# 配套 04-专家/08 章 5.4 节：从零复现 LoRA 的核心机制
import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALayer(nn.Module):
    """LoRA 核心层：冻结原权重，训练低秩增量。

    关键细节（复现时绝不能改）：
    - B 零初始化：训练初期保证 ΔW = BA = 0，不破坏预训练能力
    - A 高斯初始化：提供初始方向
    - 缩放系数 alpha / r：控制更新幅度
    """

    def __init__(self, in_features, out_features, r=8, alpha=16):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_features, in_features) * 0.02)
        self.weight.requires_grad_(False)  # 原权重冻结
        self.r, self.alpha = r, alpha
        self.A = nn.Parameter(torch.randn(in_features, r) * 0.02)  # 高斯初始化
        self.B = nn.Parameter(torch.zeros(r, out_features))        # 零初始化！
        self.scaling = alpha / r

    def forward(self, x):
        delta_w = (self.A @ self.B).T * self.scaling  # ΔW = B·A，再乘缩放
        return F.linear(x, self.weight) + F.linear(x, delta_w)  # h = Wx + ΔWx


def verify_zero_init():
    """验证：训练初期（B=0）时，LoRA 输出必须等于原权重输出"""
    layer = LoRALayer(768, 768, r=8)
    x = torch.randn(4, 768)
    before = layer(x).detach()
    with torch.no_grad():
        layer.A.data += torch.randn_like(layer.A) * 0.01  # 只动 A
    after = layer(x).detach()
    assert torch.allclose(before, after, atol=1e-6), "B 未置零时 A 的变化不应影响输出"
    print("验证通过：B 零初始化下，ΔW 对输出无影响 ✓")


def verify_nonzero_init_crashes():
    """消融：B 非零初始化 → 训练初期模型行为突变（模拟"复现失败"）"""
    layer = LoRALayer(768, 768, r=8)
    with torch.no_grad():
        layer.B.data = torch.randn_like(layer.B) * 0.01  # 违背论文初始化
    x = torch.randn(4, 768)
    out = layer(x)
    print(f"B 非零时输出幅值: {out.norm().item():.4f}（对比 B=0 时应与预训练输出一致）")


if __name__ == "__main__":
    verify_zero_init()
    verify_nonzero_init_crashes()

    # 使用方式：把任意线性层替换为 LoRALayer，只优化 A、B
    layer = LoRALayer(768, 768, r=8)
    opt = torch.optim.AdamW([layer.A, layer.B], lr=2e-4)
    print(f"可训练参数量: {sum(p.numel() for p in layer.parameters() if p.requires_grad)}"
          f"（原权重 {layer.weight.numel()} 已冻结）")
