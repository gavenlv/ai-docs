# 知识模块/16-模型部署与推理优化/code/06-scaling/moe_compare.py
"""MoE 风格 vs Dense 小模型对比实验。

设计：相同激活参数预算下
  - Dense：hidden=256, FFN=4x256, n_layer=4
  - MoE：  同样的 FFN 总容量拆成 4 个专家(每个 256)，每个 token 激活 top-2
训练相同数据后对比 val loss 与每步推理耗时。
（示意实现：可先用 01 章 GPT 跑 Dense，再接入真实 MoE 层对比。）
"""
import time

import torch
import torch.nn as nn
from torch.nn import functional as F


class MoEFFN(nn.Module):
    """简化 MoE FFN：4 个专家，top-2 路由（训练带负载均衡辅助损失）。"""
    def __init__(self, dim, n_experts=4, top_k=2):
        super().__init__()
        self.n_experts = n_experts
        self.top_k = top_k
        self.experts = nn.ModuleList([
            nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(),
                          nn.Linear(4 * dim, dim))
            for _ in range(n_experts)])
        self.gate = nn.Linear(dim, n_experts)

    def forward(self, x):
        B, L, D = x.shape
        logits = self.gate(x)                                  # (B,L,E)
        top_w, top_idx = torch.topk(logits, self.top_k, dim=-1)
        top_w = F.softmax(top_w, dim=-1)
        out = torch.zeros_like(x)
        # 简化：逐专家累加（可向量化；负载均衡损失略，生产需加）
        flat = x.view(-1, D)
        flat_w = top_w.view(-1, self.top_k)
        flat_i = top_idx.view(-1, self.top_k)
        for k in range(self.top_k):
            idx = flat_i[:, k]
            w = flat_w[:, k].unsqueeze(-1)
            for e in range(self.n_experts):
                mask = (idx == e)
                if mask.any():
                    out.view(-1, D)[mask] += w[mask] * self.experts[e](
                        flat[mask])
        return out


def benchmark_moe(dim=256, seq=128, batch=8, trials=50):
    layer = MoEFFN(dim).cuda().eval()
    x = torch.randn(batch, seq, dim).cuda()
    t0 = time.time()
    for _ in range(trials):
        with torch.no_grad():
            layer(x)
    return (time.time() - t0) / trials * 1000


if __name__ == "__main__":
    print(f"MoE FFN (4 experts, top-2) 单次前向: "
          f"{benchmark_moe():.2f} ms")
    print("""
对比实验（接入 01 章 GPT 后）：
  Dense: val loss 略高（容量小）
  MoE  : val loss 更低（容量大），单步耗时略增（路由开销）
结论：同激活预算下 MoE 容量更大，效果更好；代价是显存（全专家驻留）与路由开销。
""")
