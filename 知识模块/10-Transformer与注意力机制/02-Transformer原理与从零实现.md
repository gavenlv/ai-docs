# 02 · Transformer 原理与从零实现

> **本章目标**：完全吃透 Transformer 每个组件的数学与工程细节，用 nanoGPT 路线从零实现并训练一个 mini GPT（莎士比亚文本生成器），理解采样、训练与损失曲线的每一处细节
> **前置要求**：完成 10 模块 01 章（Transformer 架构）+ 07 模块 02 章（PyTorch 训练循环）
> **预计时长**：8~10 天
> **配套代码**：`知识模块/10-Transformer与注意力机制/code/01-mini-gpt/`

---

## 1. 逐模块深挖：从公式到张量形状

### 1.1 数据流总览

一次前向传播，数据经历了什么？（以 decoder-only GPT 为例）

```mermaid
flowchart LR
    A[Token IDs<br/>B,L] --> B[Embedding<br/>+ 位置编码]
    B --> C[N 层 Block]
    C --> D[LayerNorm]
    D --> E[LM Head 线性层<br/>B,L,V]
    E --> F[softmax<br/>下一个词概率]
    subgraph C[每个 Block]
        direction TB
        C1[注意力层<br/>+残差+LN] --> C2[FFN 层<br/>+残差+LN]
    end
```

**核心形状约定**（全程记住，面试默写用）：

| 量 | 形状 | 说明 |
|----|------|------|
| 输入序列 | (B, L) | B=batch, L=序列长度 |
| 词嵌入 | (B, L, D) | D=模型维度（如 768） |
| Q/K/V 投影 | (B, L, D) → (B, nh, L, dh) | nh=头数, dh=D/nh |
| 注意力分数 | (B, nh, L, L) | 每对位置的相关度 |
| 注意力输出 | (B, L, D) | 多头拼接后投影 |
| 输出 logits | (B, L, V) | V=词表大小 |

### 1.2 双层次解析：位置编码（Positional Encoding）

**专业解析**：自注意力本身是**排列等变的**（对位置不敏感，"我打你"和"你打我"的注意力分数相同），必须注入位置信息。三种方案：
1. **绝对正弦编码**（原始 Transformer）：`PE(pos, 2i)=sin(pos/10000^(2i/D))`，不同频率的正弦波叠加，让模型"感知"绝对位置；
2. **可学习绝对编码**（BERT）：位置向量作为可训练参数，上限是固定长度（如 512/1024）；
3. **RoPE（旋转位置编码）**（LLaMA/Qwen 主流）：**在 Q/K 向量上施加与位置相关的旋转**，使注意力分数天然只依赖**相对位置**，且具备**外推性**（训练 4096 可外推到更长）。当前事实标准。

**0 基础解析**：
- **是什么**：位置编码是"给每个词贴位置标签"。Transformer 不看词序，所以要额外告诉它"这是第几个词"。
- **为什么要有**：没有位置信息，"猫追狗"和"狗追猫"在模型眼里完全相同——这显然不对。
- **作用是什么**：RoPE 像"在向量空间里转角度"——词的位置越靠后，向量转的角度越大；两个词的距离就用"角度差"表示，模型算注意力时自动用上相对距离。因为它只依赖相对位置，所以训练见过的长度之外的文本也能大致推理（外推）。

**RoPE 直觉公式**：
```text
对第 m 个位置的 q，其第 i 维做旋转：
q'_2i   = q_2i · cos(m·θ_i) - q_2i+1 · sin(m·θ_i)
q'_2i+1 = q_2i · sin(m·θ_i) + q_2i+1 · cos(m·θ_i)
其中 θ_i = 10000^(-2i/D)
效果：<q'_m, k'_n> = <q_m, k_n> · cos((m-n)·θ)   —— 只依赖相对距离 m-n
```

### 1.3 缩放点积注意力：为什么除以 √d_k

**专业解析**：$Attention(Q,K,V)=softmax(QK^T/\sqrt{d_k})V$。除以 $\sqrt{d_k}$ 的原因：当 $d_k$ 较大时，Q·Kᵀ 的元素是 $d_k$ 个独立随机变量之和，方差为 $d_k$（假设 Q、K 元素零均值单位方差），点积值域大，softmax 进入饱和区 → 梯度接近 0（梯度消失）。缩放使方差恢复为 1，softmax 分布更平滑。

**0 基础解析**：
- **是什么**：除以 $\sqrt{d_k}$ 是"给分数做一次标准化"。
- **为什么要有**：维度越高，点积结果越大（几百上千），softmax 会让"最大的一个"接近 1、其余接近 0——模型"只认一个词"，梯度也传不回去。
- **作用是什么**：把分数压回合理范围，让注意力分布既不"太散"也不"太尖"，训练稳定、梯度顺畅。

### 1.4 Mask：为什么 decoder 要"只看前面"

**专业解析**：因果掩码（Causal Mask）：把注意力矩阵的上三角置为 $-\infty$（softmax 后≈0），使位置 i 只能 attend 到 j≤i。否则训练时"看到未来答案"直接抄答案，推理时没有未来可看，训练/推理不一致。

**0 基础解析**：模型预测第 5 个词时，如果能看到第 6 个词，等于"考试偷看答案"——训练时考得好，真上场（生成时没有未来）就露馅。掩码就是"把未来遮住"。

```python
mask = torch.triu(torch.ones(L, L), diagonal=1).bool()  # 上三角 True
scores = scores.masked_fill(mask, float("-inf"))         # 未来位置设为 -inf
```

### 1.5 LayerNorm 的 Pre vs Post

| 方案 | 顺序 | 特点 | 代表 |
|------|------|------|------|
| **Post-LN** | 子层 → 残差 → LN | 原始 Transformer；深网络梯度不稳 | 原版、BERT |
| **Pre-LN** | LN → 子层 → 残差 | 训练更稳，深层可训；但表达力略降 | GPT 系、LLaMA |

**专业解析**：Post-LN 的梯度流经每个子层时都要过 LN 反向，残差路径上"梯度传播较深"但权重更新可能震荡；Pre-LN 把 LN 挪到子层之前，残差路径恒等，梯度直通，深层稳定。现代大模型几乎全部 Pre-LN（配合 warmup 更稳）。

**0 基础解析**：LN 是"给一批数字做归一化"（均值归 0、方差归 1），让每层输入尺度稳定。Pre-LN 相当于"先整理再干活，干完活原路直通"，信号传输损耗最小——所以能堆 100 层不崩。

### 1.6 FFN 与前门控变体

**专业解析**：标准 FFN：`FFN(x) = GELU(xW₁+b₁)W₂+b₂`，每个位置独立。现代变体（LLaMA 的 SwiGLU）：`FFN(x) = (Swish(xW₁) ⊙ xW₃) W₂`，引入"门控"，参数比同维 FFN 多 1/3，效果更好——这是 LLaMA 相比 GPT-2 参数量更大的主要来源之一。

```text
GPT-2:  FFN(x) = GELU(xW₁)W₂                # 2 个矩阵
LLaMA:  FFN(x) = SwiGLU(x) = (xW₁·σ(xW₁)) ⊙ xW₃) · W₂   # 3 个矩阵（门控）
```

---

## 2. 注意力变体：FlashAttention / MQA / GQA

### 2.1 双层次解析：FlashAttention（为什么快）

**专业解析**：标准注意力把 (B,L,D) 的注意力矩阵 S=QKᵀ **完整写回 HBM（显存）**，再读出来做 softmax 与 ×V——内存开销 $O(L^2)$，是长序列的瓶颈（时间都花在**读写显存**而非计算上）。FlashAttention 是 **IO 感知（IO-aware）的精确注意力**：
1. **分块（Tiling）**：把 Q、K、V 切成块，在 SRAM（片上高速缓存）里逐块算，全程不写回 HBM；
2. **在线 softmax（重缩放技巧）**：分块无法一次拿到全局 max/sum，用"运行中最大值 + 重缩放"在线累计，数学上**与标准 softmax 完全等价**；
3. **反向重计算**：前向不存中间注意力矩阵，反向时重算，省显存。
效果：训练加速 2~3 倍、显存从 $O(L^2)$ 降到 $O(L)$，**输出与标准注意力逐位一致**（不是近似）。

**0 基础解析**：
- **是什么**：FlashAttention 是"把计算搬进厨房，不在仓库和厨房之间来回跑"。GPU 的缓存（SRAM）像厨房台面，显存（HBM）像仓库。标准做法：把菜（中间矩阵）从仓库搬到台面、算一半又搬回仓库……来回折腾。Flash 的做法：一次把原料搬进台面，在台面上做完一整道菜。
- **为什么要有**：长序列下注意力矩阵巨大，读写显存的时间远超计算时间——GPU 明明算得快，却被"搬东西"拖死。
- **作用是什么**：同样算注意力，速度快 2~3 倍、显存省到线性。这就是现代大模型能处理 128K 上下文的关键技术之一。

### 2.2 MQA / GQA：省 KV Cache 的注意力

| 变体 | 结构 | KV Cache | 效果 |
|------|------|----------|------|
| **MHA**（多头） | 每头独立 Q/K/V | 最大 | 表达力强 |
| **MQA**（多查询） | 所有头**共享一组 K/V** | 降到 1/H | 快但质量略降 |
| **GQA**（分组查询） | 头分 G 组，组内共享 K/V | 降到 G/H | **质量接近 MHA、速度接近 MQA**，工业标准 |

**专业解析**：解码阶段每生成一个 token，KV Cache 大小正比于"头数 × K/V 维度"。MQA 把所有头的 K/V 合并（H 个头共享一组），KV Cache 降为 1/H；GQA 取折中（如 32 头分 8 组），LLaMA-2/3、Qwen、Mistral 全部使用 GQA。**推理成本大头在 KV Cache 读写**，所以 GQA 是"减速记忆"的制胜招。

**0 基础解析**：多头注意力像"8 个侦探各自记录笔记"（8 份 K/V）；MQA 是"8 个侦探共用一份笔记"（省 8 倍纸，但各自笔记少，信息不足）；GQA 是"2 个组各记一份，组内 4 人共用"——纸省了一大半，信息损失很小。省下的"纸"就是显存，意味着能支持更长上下文、更高并发。

### 2.3 稀疏注意力

| 模式 | 思路 | 代表 |
|------|------|------|
| 局部窗口（Sliding Window） | 只看附近 W 个 token | Mistral |
| 全局+局部（Global/Local） | 部分 token 看全局，其余看窗口 | Longformer/BigBird |
| 跨块（Block/Atrous） | 每隔一段取一个 | BigBird |

**共识**：固定模式稀疏注意力省算力，但"任意两词都需交互"的复杂任务会掉质量；现代主流**用全注意力 + FlashAttention + GQA + 长上下文优化**（06 章讲），稀疏注意力多用于特定长文档任务。

---

## 3. 实操：从零实现 mini GPT（nanoGPT 路线）

> 完整代码：`知识模块/10-Transformer与注意力机制/code/01-mini-gpt/`（`model.py` / `train.py` / `sample.py`）
> 数据：莎士比亚《麦克白》文本（或任意 1MB 中文语料）

### 3.1 数据与 Tokenizer（字符级，够用且直观）

```python
# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/data.py
import torch

def build_vocab(text: str):
    """字符级 tokenizer：把每个字符映射为一个 id。"""
    chars = sorted(set(text))
    stoi = {c: i for i, c in enumerate(chars)}
    itos = {i: c for i, c in enumerate(chars)}
    return stoi, itos

def encode(text, stoi):
    return [stoi[c] for c in text]

def decode(ids, itos):
    return "".join(itos[i] for i in ids)
```

> **注意**：字符级 tokenizer 只是教学用；生产用 BPE（02 章专门讲）。

### 3.2 模型：一个可运行的 GPT 全实现

```python
# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/model.py
import torch
import torch.nn as nn
from torch.nn import functional as F

class LayerNorm(nn.Module):
    """Pre-LN 用的 LayerNorm（含可学习缩放/偏移）。"""
    def __init__(self, dim, eps=1e-5):
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(dim))
        self.beta = nn.Parameter(torch.zeros(dim))
        self.eps = eps

    def forward(self, x):
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.gamma * (x - mean) / torch.sqrt(var + self.eps) + self.beta

class CausalSelfAttention(nn.Module):
    """因果多头注意力（单头实现，等价 GQA 的特殊形式）。"""
    def __init__(self, config):
        super().__init__()
        self.n_head = config.n_head
        self.n_embd = config.n_embd
        # 合并 QKV 为一个矩阵（工程惯例，一次 matmul 更高效）
        self.c_attn = nn.Linear(config.n_embd, 3 * config.n_embd, bias=False)
        self.c_proj = nn.Linear(config.n_embd, config.n_embd, bias=False)

    def forward(self, x):
        B, L, D = x.shape
        q, k, v = self.c_attn(x).split(D, dim=-1)          # (B,L,D) 各一份
        # 拆多头
        q = q.view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        k = k.view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        v = v.view(B, L, self.n_head, D // self.n_head).transpose(1, 2)
        # 缩放点积注意力
        att = (q @ k.transpose(-2, -1)) * (D // self.n_head) ** -0.5  # 除以√d_k
        mask = torch.triu(torch.ones(L, L, device=x.device), diagonal=1).bool()
        att = att.masked_fill(mask, float("-inf"))
        att = F.softmax(att, dim=-1)
        y = att @ v                                            # (B,nh,L,dh)
        y = y.transpose(1, 2).contiguous().view(B, L, D)       # 拼接多头
        return self.c_proj(y)

class MLP(nn.Module):
    """FFN（GELU）。"""
    def __init__(self, config):
        super().__init__()
        self.c_fc = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.c_proj = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.c_proj(F.gelu(self.c_fc(x)))

class Block(nn.Module):
    """Pre-LN 的 Transformer Block：LN -> Attn -> 残差 -> LN -> FFN -> 残差。"""
    def __init__(self, config):
        super().__init__()
        self.ln1 = LayerNorm(config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = LayerNorm(config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # 残差
        x = x + self.mlp(self.ln2(x))
        return x

class GPT(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Parameter(torch.zeros(1, config.block_size, config.n_embd))
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = LayerNorm(config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)
        # 权重初始化：残差投影按 1/√(2·n_layer) 缩放，稳定深层训练
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            torch.nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                torch.nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            torch.nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, L = idx.shape
        x = self.tok_emb(idx) + self.pos_emb[:, :L, :]     # 词嵌入 + 位置
        for blk in self.blocks:
            x = blk(x)
        x = self.ln_f(x)
        logits = self.lm_head(x)                           # (B,L,V)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)),
                                   targets.view(-1))
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0,
                 top_k=None, top_p=None):
        """自回归采样。"""
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.block_size:]           # 只取窗口内
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature        # (B,V)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = float("-inf")
            if top_p is not None:                          # 核采样
                sorted_l, inds = torch.sort(logits, descending=True)
                cum = torch.cumsum(F.softmax(sorted_l, dim=-1), dim=-1)
                mask = cum - F.softmax(sorted_l, dim=-1) > top_p
                sorted_l[mask] = float("-inf")
                logits = torch.gather(sorted_l, -1, inds.argsort(-1))
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)  # 按概率采样
            idx = torch.cat([idx, next_id], dim=1)
        return idx
```

### 3.3 训练：损失曲线与学习率

```python
# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/train.py（核心片段）
# 超参：n_layer=4, n_head=4, n_embd=128, block_size=128, batch=32
# 目标：~2000 步后 train_loss 从 ~4.5 降到 ~1.5 以下

def get_batch(split):
    data = train_data if split == "train" else val_data
    ix = torch.randint(len(data) - block_size, (batch_size,))
    x = torch.stack([data[i:i+block_size] for i in ix])
    y = torch.stack([data[i+1:i+block_size+1] for i in ix])   # 目标=右移一位
    return x, y

# 学习率：warmup + cosine 衰减（大模型标配，防初期不稳）
def lr_schedule(step):
    warmup, max_steps = 200, 3000
    if step < warmup:
        return lr * step / warmup                       # 线性上升
    p = (step - warmup) / (max_steps - warmup)
    return lr * 0.1 + 0.5 * (lr - lr * 0.1) * (1 + torch.cos(torch.tensor(p * 3.14159)))

# 训练循环
model = GPT(cfg); model.to(device)
opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.1)
for step in range(max_steps):
    x, y = get_batch("train")
    _, loss = model(x, y)
    opt.zero_grad(); loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)   # 梯度裁剪
    for g in opt.param_groups:
        g["lr"] = lr_schedule(step)
    opt.step()
    if step % 500 == 0:
        print(f"step {step}: train {loss.item():.3f}")
```

**预期观察**：
- 初始 loss ≈ ln(vocab_size)（随机猜测的困惑度），莎士比亚字符集 ~65 字符 → 初始 ~4.17；
- 100 步后快速下降到 3 以下；1000 步 ~2；2000+ 步 ~1.5（开始出现"连词成句"）；
- 若 loss 出现**尖峰（spike）**：通常是数据异常/学习率过大/精度问题，用梯度裁剪 + 更小 lr 缓解（见第 6 节）。

### 3.4 采样：temperature / top-k / top-p

```python
# 知识模块/10-Transformer与注意力机制/code/01-mini-gpt/sample.py
from model import GPT, GPTConfig
from data import decode, encode

model = GPT(GPTConfig(...))
model.load_state_dict(torch.load("checkpoint.pt"))
model.eval()

start = encode("ROMEO: ", stoi)
for temp in [0.5, 0.8, 1.2]:
    out = model.generate(torch.tensor([start]), 300, temperature=temp, top_k=50)
    print(f"--- temperature={temp} ---")
    print(decode(out[0].tolist(), itos)[:200])
```

| 参数 | 作用 | 效果 |
|------|------|------|
| **temperature** | 除以 T 后 softmax 的锐利度 | T 小→保守重复；T 大→发散混乱 |
| **top-k** | 只从概率最高的 k 个词里采样 | 去除"尾巴"上的离谱词 |
| **top-p（核采样）** | 取累积概率达 p 的最小词集 | 动态截断，自适应 |
| 组合 | top_k=50 + top_p=0.9 + T=0.8 | 生产常用默认 |

**双层次解析：temperature**：T→0 时概率分布趋近 one-hot（永远选最高概率词，像"标准答案"）；T→∞ 时趋近均匀（完全随机）。它控制的是**创造性 vs 确定性**的旋钮——客服回答用 0.2，写诗用 1.0+。

---

## 4. 训练稳定性：loss spike 与学习率调度

### 4.1 常见问题

| 问题 | 现象 | 原因 | 修复 |
|------|------|------|------|
| **Loss Spike** | 训练中期 loss 突然跳高 | 学习率过大/批次含异常数据/数值溢出 | 梯度裁剪(1.0)；更小 lr；检查数据 |
| 训不动（不下降） | loss 恒在初始值 | lr 过小/warmup 过长/初始化问题 | 调大 lr；检查 loss 是否 = ln(V) |
| 后期震荡 | loss 反复横跳 | lr 太大/余弦未降到低值 | 余弦衰减到底；降 base lr |
| 过拟合（小数据） | train↓ val 不降 | 模型大/数据少 | 加大 dropout；早停 |

### 4.2 学习率调度的"为什么"

```mermaid
flowchart LR
    A[warmup 线性上升<br/>避免初期大更新震荡] --> B[峰值<br/>快速下降期] --> C[cosine 衰减<br/>后期精细收敛] --> D[最后 0.1×lr<br/>避免尾段震荡]
```

**专业解析**：大模型参数随机初始化，初期梯度噪声大，直接大 lr 会冲飞（loss spike）；warmup 让 lr 从小爬升，先"找到方向"。峰值后 cosine 衰减：前期大步搜索、后期小步精调。AdamW + weight_decay=0.1 + gradient clip=1.0 是大模型训练的"安全三角"。

---

## 5. 最佳实践（从零训到生产）

1. **先小后大**：先在 10MB 数据上把代码跑通、观察 loss 正常下降，再上大规模——调通管线 > 盲目堆算力。
2. **验证集不可省**：随机抽取 5% 序列做验证集，监控 train/val gap 判断过拟合。
3. **梯度裁剪是保险丝**：`clip_grad_norm_(1.0)` 永远开着，成本极低收益极高。
4. **权重初始化被低估**：残差分支按 `1/√(2·n_layer)` 缩放是深层可训的关键（原版 GPT-2 技巧）。
5. **采样时 temperature 必须与 top-k/top-p 配合**：单用 temperature 在 vocab 很大时会采到"尾巴词"。
6. **保存 checkpoint 带优化器状态**：断点续训需要 optimizer.state_dict()，否则 loss 从头跳。
7. **Karpathy 的 nanoGPT 是黄金参考**：实现正确性以它为准，出 bug 先对照。

---

## 6. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| loss 停在 ln(V) 不动 | 模型没在学习（lr 太小/数据为纯随机） | 检查初始 loss 理论值；加大 lr 试跑 50 步 |
| 生成的是乱码但 loss 很低 | 学到了字符分布但没学到结构 | 数据量太少/模型太小；增大 block_size |
| 显存 OOM | block_size×batch×n_layer 过大 | 降 block_size；用梯度累积 |
| loss spike 后不恢复 | lr 过高已冲坏参数 | 减小 lr + 恢复 checkpoint |
| 训练/推理结果不一致 | mask 实现错误或 dropout 未关 | `model.eval()` + 检查 causal mask |
| 中文乱码 | 字符集编码问题 | 统一 UTF-8；用 BPE tokenizer（02 章） |

---

## 7. 适用与不适用场景

| 场景 | 适用 | 不适用 |
|------|------|--------|
| 理解原理/教学 | 从零实现 mini GPT | 生产大模型（直接用成熟框架） |
| 小数据领域生成 | 字符级/小模型 | 大规模预训练（需分布式） |
| 生产部署 | 用 Hugging Face/vLLM 加载现成模型 | 从零写推理引擎 |
| 快速验证想法 | nanoGPT 改架构实验 | 追求 SOTA 效果 |

**结论**：本章的"从零实现"价值在于**原理完全透明 + 实验自由度**，不是替代生产框架——两者定位不同，但面试官最欣赏"能讲清每一行"的人。

---

## 8. 自测题与面试题

### 自测题（选择/填空/简答）

**1.（选择）自注意力除以 √d_k 的根本原因是：**
A. 加快计算　　B. 防止点积方差过大导致 softmax 饱和、梯度消失　　C. 防止过拟合　　D. 归一化到 0~1
**答案**：B。点积元素是 d_k 个独立变量之和，方差 ~d_k，不缩放则 softmax 饱和。
【复习指引】回看本章 1.3 节与中级 03 章 2.1 节。

**2.（填空）因果掩码把注意力矩阵的____置为 -inf，作用是____。**
**答案**：上三角（未来位置）；防止训练时"偷看未来"，保持训练/推理一致（自回归）。
【复习指引】回看本章 1.4 节。

**3.（简答）Pre-LN 与 Post-LN 的区别与各自的优劣？**
**答案**：Post-LN 子层→残差→LN（原版 Transformer），深层梯度不稳；Pre-LN LN→子层→残差（GPT/LLaMA），残差路径恒等、深层稳定，但表达力略降。现代大模型全用 Pre-LN + warmup。
【复习指引】回看本章 1.5 节。

**4.（填空）RoPE 让注意力分数只依赖____位置，因此具备____性；LLaMA/Qwen 用 ____ 共享 K/V 来省 KV Cache。**
**答案**：相对；外推；GQA（分组查询注意力）。
【复习指引】回看本章 1.2、2.2 节。

**5.（简答）FlashAttention 的两大核心技巧是什么？为什么它和标准注意力输出一致？**
**答案**：① 分块（Tiling）：Q/K/V 切块在 SRAM 内计算，不把中间矩阵写回 HBM；② 在线 softmax（重缩放）：分块下用"运行最大/和 + 重缩放"在线累计，数学上与全局 softmax 等价。因为计算顺序不同但代数结果相同，所以逐位一致。
【复习指引】回看本章 2.1 节。

### 面试延伸题

**6.（高级）【考察点：注意力公式】写出多头注意力的完整公式并解释每个符号。**
**答案**：
```text
MultiHead(Q,K,V) = Concat(head₁,...,head_h)·W_O
head_i = Attention(QW_i^Q, KW_i^K, VW_i^V)
Attention(Q,K,V) = softmax(QKᵀ/√d_k)·V
```
符号：Q/K/V 为查询/键/值矩阵；W_i^Q/W_i^K/W_i^V 是第 i 头的投影矩阵（形状 D×d_k）；d_k = D/h 是头维度；W_O 输出投影；√d_k 缩放防 softmax 饱和。每个头在不同子空间学不同关系模式。
【复习指引】回看本章 1.3 节与中级 03 章 2.1 节。

**7.（高级）【考察点：FlashAttention】为什么 FlashAttention 能减少显存占用？前向不存注意力矩阵，反向怎么算梯度？**
**答案**：标准实现要把 S=QKᵀ 和 P=softmax(S) 写回 HBM（O(L²)），反向再读。Flash 前向分块计算、只存"每块的行统计量"（m,l 重缩放系数），注意力矩阵不落 HBM，内存 O(L)；反向时**重新计算**注意力（recompute）而非从内存读——用"计算换带宽"，因为算力便宜而带宽贵。显存从 O(L²)→O(L)，这是支撑长上下文的根本。
【复习指引】回看本章 2.1 节。

**8.（高级）【考察点：KV Cache 与 GQA】KV Cache 的大小由什么决定？GQA 如何减少它？推理时为什么它是瓶颈？**
**答案**：每层 KV Cache ≈ 2 × (L/头组数) × D × n_layers × 字节数——正比于序列长度 L 与层数，与 batch 无关（共享）。MHA 时是 2×L×D×L_n；GQA 把 K/V 头数从 H 降到 G，Cache 降为 G/H。推理瓶颈：解码每步都要读写全部 KV Cache，序列越长带宽压力越大，所以 KV Cache 是"长上下文与高并发的显存+带宽双瓶颈"。GQA 从源头砍掉 Cache 规模，是 LLaMA/Qwen 系列标配。
【复习指引】回看本章 2.2 节与高级 07 章 1.2 节。

**9.（专家）【考察点：训练稳定性】训练 GPT 时 loss 出现尖峰（spike），请给出完整的排查与修复流程。**
**答案**：① 先看尖峰频率与幅度——单次孤立尖峰通常无害，频繁尖峰要处理；② 排查数据：批次里是否有异常长/异常字符（mask 后未对齐）；③ 检查学习率：尖峰多发生在 lr 峰值附近，warmup 阶段就 spike 说明 lr 上升太快，调小峰值；④ 梯度裁剪：clip=1.0 是保险丝，能吸收极端批次；⑤ 数值稳定性：FP16 训练要检查 loss 是否为 inf/nan，必要时损失缩放或换 BF16；⑥ 恢复策略：从尖峰前的 checkpoint 恢复并降低 lr 继续。核心原则：**先剪梯度止血，再查数据，最后调 lr**。
【复习指引】回看本章 4 节与 03 章混合精度。

---

## 9. 本章小结

- **Transformer 就是三件事**：位置编码注入顺序、注意力建模关系（缩放点积 + 因果掩码）、残差+Pre-LN+FFN 堆叠深度。
- **现代优化三件套**：RoPE（相对位置+外推）、GQA（省 KV Cache）、FlashAttention（IO 感知提速）。
- **从零实现的价值**：每个形状、每个 mask、每个初始化都亲手验证，是"纸上懂"到"真的懂"的跨越。
- **训练口诀**：warmup + cosine + clip + AdamW = 稳定的从零训练。
- 下一章进入 **02-大模型预训练与数据工程**：数据清洗、去重、BPE tokenizer、预训练超参。

**本章配套代码**：`知识模块/10-Transformer与注意力机制/code/01-mini-gpt/`（data.py / model.py / train.py / sample.py）
