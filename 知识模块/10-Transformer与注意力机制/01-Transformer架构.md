# 01 · Transformer 架构

> **本章目标**：透彻理解自注意力、多头注意力、位置编码，掌握 BERT 与 GPT 的架构差异，能跑通 Hugging Face 下游任务
> **前置要求**：完成 08 模块 01 章（CNN）+ 09 模块 01 章（RNN）
> **预计时长**：5~7 天
> **配套代码**：`知识模块/10-Transformer与注意力机制/code/03-transformer/`

---

## 1. 为什么需要 Transformer

**痛点回顾**：RNN 必须**串行**读序列（第 t 步依赖第 t-1 步），长序列慢、记忆有限；CNN 感受野有限，需要堆很多层才能看到全局。

**Transformer 的回答**：**并行 + 全局**。用**自注意力（Self-Attention）**让每个 token 直接"看"序列中所有其他 token，一步建模全局依赖；所有位置可同时计算（并行）。

```mermaid
flowchart LR
    A[RNN<br/>串行, 长距离弱] --> C[Transformer<br/>并行, 全局依赖一步到位]
    B[CNN<br/>局部, 需堆层] --> C
```

---

## 2. 核心组件

### 2.1 自注意力（Self-Attention）

**思想**：每个词在表示自己时，按"相关度"聚合全序列其他词的信息。"我欠银行很多钱，被列入黑名单"——"银行"要关注"欠钱、黑名单"才能正确理解。

**三步计算**（面试必默写）：

```text
1. 每个 token 生成三个向量：Q(Query 查询) = x·Wq, K(Key 键) = x·Wk, V(Value 值) = x·Wv
2. 计算注意力分数：score = Q·Kᵀ / √d_k   （除以 √d_k 防止点积过大，softmax 梯度消失）
3. 加权聚合：Attention = softmax(score) · V

Attention(Q,K,V) = softmax(QKᵀ/√d_k)·V
```

```mermaid
flowchart TD
    A[输入词向量 x] --> B[Q 查询<br/>我关注谁]
    A --> C[K 键<br/>谁能被关注]
    A --> D[V 值<br/>被关注的内容]
    B --> E[Q·Kᵀ 相似度]
    C --> E
    E --> F[softmax 归一化<br/>注意力权重]
    F --> G[权重 × V 聚合<br/>新表示]
```

#### 双层次解析：自注意力

**专业解析**：自注意力将输入序列映射为输出序列，每个输出位置是**全序列 V 的加权和**，权重由 Q-K 点积经 softmax 归一化决定（缩放因子 $\sqrt{d_k}$ 稳定梯度）。复杂度 $O(n^2 d)$：与序列长度平方成正比——这是它并行高效、但长序列昂贵的根源。

**0 基础解析**：
- **是什么**：自注意力是"每个词在全句中开会"：开会时每个词都问"谁和我最相关？"（Q 问、K 答），按相关度打分，再把相关词的内容（V）加权汇总进自己的理解里。
- **为什么要有**：句子理解需要全局信息——"它"指代谁要往前找，"欠钱"要往后看"黑名单"。老方法（RNN）要一步步传、传久了就忘；自注意力**一步直达**，任何两个词之间只隔一次计算。
- **作用是什么**：它让每个词的新表示 = 自己 + 全句相关词的精华。所有现代大模型的底层都是它——你用的 ChatGPT、DeepSeek 就是在无数层自注意力上做这件事。

### 2.2 多头注意力（Multi-Head Attention）

**思想**：不只用一套 Q/K/V，而是切成多组并行（如 8 个头），每头学不同的关注模式（一个头关注语法关系、一个头关注语义相似、一个头关注位置远近），最后拼接。

```text
多头输出 = Concat(head₁, head₂, ..., head₈)·W₀
每个 head 用不同投影矩阵学习不同子空间的关系
```

**直观**：一个人看句子可能只注意到一种关系；8 个"分身"各看各的角度，信息更全面。

### 2.3 位置编码（Positional Encoding）

**问题**：自注意力对位置不敏感（"我打你"和"你打我"的注意力图相同），必须注入位置信息。

**方案**：
- **正弦位置编码**（原始 Transformer）：用不同频率的正弦/余弦函数生成位置向量，加到输入上
- **可学习位置编码**（BERT）：把位置也当参数学习
- **RoPE（旋转位置编码）**（LLaMA/Qwen 等现代模型）：在 Q/K 中旋转向量注入相对位置，外推性更好，长文本主流

---

## 3. Transformer 整体架构

```mermaid
flowchart TD
    subgraph Encoder 编码器
        E1[输入 Embedding + 位置编码] --> E2[多头自注意力]
        E2 --> E3[残差 + LayerNorm]
        E3 --> E4[前馈网络 FFN]
        E4 --> E5[残差 + LayerNorm]
    end
    subgraph Decoder 解码器
        D1[输出 Embedding + 位置编码] --> D2[带掩码自注意力<br/>只能看已生成词]
        D2 --> D3[交叉注意力<br/>看编码器输出]
        D3 --> D4[前馈网络]
    end
    E5 --> D3
```

| 组件 | 作用 |
|------|------|
| 残差连接 + LayerNorm | 稳定深层训练（归一化在特征维，适合变长序列） |
| 前馈网络 FFN | 每个位置独立做非线性变换（`Linear → ReLU → Linear`） |
| Masked Self-Attention | 解码器只能看"当前位置及之前"的词（自回归） |
| 交叉注意力 | 解码器从编码器的输出中"读取信息" |

---

## 4. BERT vs GPT：两种架构范式

| | BERT（Encoder-only） | GPT（Decoder-only） |
|---|---|---|
| 训练任务 | **掩码语言模型**（随机遮住词预测） | **下一个词预测**（自回归） |
| 方向 | 双向（看前后文） | 单向（只看上文） |
| 擅长 | 理解任务：分类、抽取、检索、排序 | 生成任务：对话、写作、代码、翻译 |
| 代表 | BERT、RoBERTa、DeBERTa | GPT 系列、LLaMA、Qwen、DeepSeek |
| 应用 | 语义搜索、NER、情感分析 | 对话助手、Agent、内容生成 |

```mermaid
flowchart LR
    subgraph BERT 理解型
        B1[CLS] --> B2[...
        我 MASK 你] --> B3[预测 MASK=爱]
    end
    subgraph GPT 生成型
        G1[我] --> G2[爱] --> G3[你] --> G4[预测下一个词]
    end
```

**关键洞察**：2023 年后工业界"Decoder-only 一统天下"——GPT 也能做理解任务（靠指令微调与上下文），而 BERT 不能做生成。但 BERT 类模型在检索/向量表示上仍有位置（如 embedding 模型）。

---

## 5. 实操：Hugging Face 用 BERT 做情感分类

```python
# 知识模块/10-Transformer与注意力机制/code/03-transformer/bert_sentiment.py
from datasets import load_dataset
from transformers import (
    AutoTokenizer, AutoModelForSequenceClassification,
    TrainingArguments, Trainer,
)

# 1. 加载模型与分词器（中文用 chinese-roberta-wwm）
model_name = "uer/roberta-base-finetuned-jd-binary-chinese"  # 或 bert-base-chinese
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForSequenceClassification.from_pretrained(model_name, num_labels=2)

# 2. 数据（IMDB 或自己的 CSV）
dataset = load_dataset("imdb")
def preprocess(batch):
    return tokenizer(batch["text"], truncation=True, padding="max_length", max_length=256)
dataset = dataset.map(preprocess, batched=True)

# 3. 训练参数
args = TrainingArguments(
    output_dir="./bert_imdb",
    num_train_epochs=2, per_device_train_batch_size=16,
    evaluation_strategy="epoch", save_strategy="epoch",
    learning_rate=2e-5, weight_decay=0.01, fp16=True,
)

# 4. Trainer 一句话完成训练
trainer = Trainer(
    model=model, args=args,
    train_dataset=dataset["train"], eval_dataset=dataset["test"],
    tokenizer=tokenizer,
)
trainer.train()

# 5. 推理
inputs = tokenizer("This film is amazing!", return_tensors="pt")
out = model(**inputs)
print("正面" if out.logits.argmax() == 1 else "负面")
```

**预期结果**：BERT-base 微调 IMDB 2 epoch 准确率 **93~95%**（LSTM 只有 ~85%——Transformer 的巨大优势）。中文场景用 `bert-base-chinese` 或 `hfl/chinese-roberta-wwm-ext`。

---

## 6. 最佳实践

- **直接复用 Hugging Face**：别自己实现 BERT/GPT，用 `transformers` 库，一行加载预训练权重
- **学习率要小**：微调 Transformer 常用 `2e-5 ~ 5e-5`，配 warmup 比例 5~10%
- **max_length 合理设置**：截断到任务所需（分类 128~256 足够），过长浪费显存
- **fp16/bf16 混合精度**：显存减半、速度翻倍，`TrainingArguments(fp16=True)`（A100/H100 用 bf16）
- **梯度累积**：batch 太大放不下时 `gradient_accumulation_steps` 等效增大 batch
- **长文本**：超 512 用长文本模型（Longformer、Qwen-2.5-7B 等支持 32K+）

---

## 7. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| OOM | 序列长 + batch 大 | 减 max_length/batch、开 fp16、梯度累积 |
| loss 不降 | lr 太大/数据没对齐 | lr 2e-5 起步；确认 tokenizer 与模型匹配 |
| 中文乱码/分词怪 | 用了英文 tokenizer | 中文用中文预训练模型与对应 tokenizer |
| 训练慢 | 序列 512 全量 attention | 用截断；考虑蒸馏/量化模型 |
| 效果不如 LSTM | 数据极少/任务简单 | Transformer 需更多数据；小任务可回退传统模型 |

---

## 8. 适用与不适用场景

| 场景 | Transformer | 说明 |
|------|-------------|------|
| 长文本/全局依赖 | ✅ 强项 | 一步建模全局，可并行 |
| 大规模语料预训练 | ✅ 唯一选择 | 所有 LLM 的底座 |
| 机器翻译/摘要/生成 | ✅ 强项 | Decoder/Encoder 架构适配 |
| 超长序列（>10 万） | ⚠️ 注意 | 自注意力 O(n²)，用稀疏注意力/窗口注意力 |
| 极短任务/低延迟嵌入式 | ⚠️ 可选 | 用蒸馏小模型；纯规则更快 |
| 图像（原始像素级任务） | ⚠️ 需改造 | ViT 需要海量数据，小数据 CNN 更稳 |

---

## 9. 自测题与面试题

### 动手自测

1. **手写 20 行内的自注意力计算**（用 PyTorch 实现单头）。
   **答案**：
   ```python
   import torch, torch.nn.functional as F
   def self_attention(x, Wq, Wk, Wv):   # x: (B, L, D)
       q, k, v = x@Wq, x@Wk, x@Wv
       scores = q @ k.transpose(-2, -1) / (q.size(-1) ** 0.5)
       return F.softmax(scores, dim=-1) @ v
   ```
   核心三步：投影出 Q/K/V → 缩放点积算相似度 → softmax 后加权聚合 V。
   【复习指引】回看本章"2.1 自注意力"。

2. **对比实验**：相同数据下 LSTM vs BERT 的情感分类准确率差距。
   **答案**：IMDB 上 LSTM ~85%、BERT ~94%。原因：BERT 在大规模语料上预训练（学到丰富语言知识）+ 双向注意力全局建模；LSTM 无预训练、单向串行。差距在数据多时更明显。
   【复习指引】回看本章"5. 实操"与 02 章。

3. **把 BERT 换成 GPT 类模型（如 Qwen-2.5-0.5B）做情感分类**，观察架构差异的影响。
   **答案**：Decoder-only 也能做分类（在最后 token 输出上接分类头），但理解任务通常不如同规模 Encoder 模型；它真正强在生成。实验会让你直观理解"架构适配任务"。
   【复习指引】回看本章"4. BERT vs GPT"。

### 面试延伸

- **自注意力的时间复杂度？如何优化长序列？**
  **答案**：标准自注意力 $O(n^2 \cdot d)$（n 为序列长度）。优化：①稀疏注意力（Longformer 每 token 只看窗口 + 全局 token）；②线性注意力（核方法近似，复杂度 O(n)）；③窗口/滑动注意力（Mistral、GPT-4 部分层）；④FlashAttention（IO 优化，显存省、快但不改复杂度）；⑤RoPE 等配合。工程上主流是"窗口注意力 + FlashAttention + 稀疏因子"组合。
  【难度】中级　【考察点】注意力复杂度　【复习指引】回看本章"2.1"与"8. 超长序列"。

- **为什么要除以 √d_k？**
  **答案**：Q·K 点积的方差随维度 d_k 增长（每个分量独立同分布时，和方差 ~ d_k）。不缩放会导致点积过大，softmax 进入"饱和区"，梯度趋近于 0（softmax 输出极端 0/1，导数小）。除以 √d_k 让点积方差回到 1，softmax 梯度稳定。
  【难度】中级　【考察点】缩放因子　【复习指引】回看本章"2.1"。

- **多头注意力为什么比单头好？**
  **答案**：①**多子空间**——不同头学到不同关系类型（语法、语义、位置、指代），表达能力更强；②**集成效应**——8 个头相当于 8 个弱注意力器的集成，鲁棒；③**并行**——多头计算可并行，不增加总 FLOPs（拼接后线性投影）。注意：头太多会让每头维度过小，效果反而下降（常见经验 8~64 头）。
  【难度】中级　【考察点】多头机制　【复习指引】回看本章"2.2"。

- **BERT 和 GPT 的训练任务各是什么？为什么 GPT 适合生成？**
  **答案**：BERT 用**掩码语言模型**（遮词预测）+ 下一句预测，双向上下文，产出"理解型"表示；GPT 用**自回归下一个词预测**，单向，产出"生成型"模型——生成天然是逐词自回归过程，GPT 的训练与生成目标完全一致，所以适合生成。BERT 双向所以理解更强，但无法自回归生成（除非加 Decoder 结构）。
  【难度】中级　【考察点】架构范式　【复习指引】回看本章"4. BERT vs GPT"。

- **位置编码的作用？RoPE 为什么流行？**
  **答案**：自注意力本身置换不变（打乱顺序注意力不变），必须显式注入位置。RoPE（旋转位置编码）通过旋转 Q/K 向量的方式编码**相对位置**：两个 token 的距离只体现在它们的 Q、K 内积的旋转角上。流行原因：①相对位置建模更符合语言直觉；②更好的长度外推（训练 8K 能用 32K）；③无需额外参数，推理高效。
  【难度】中级　【考察点】位置编码　【复习指引】回看本章"2.3"。

- **LayerNorm 和 BatchNorm 的区别？Transformer 为什么用 LayerNorm？**
  **答案**：BatchNorm 在**样本维**归一化（每个特征跨 batch 统计），依赖 batch 大小且训练/推理行为不同；LayerNorm 在**特征维**归一化（每个样本自己归一化），不依赖 batch。Transformer 用 LayerNorm 的原因：①推理时长度可变、batch 可小，BN 不稳定；②序列各位置共享归一化参数，对变长输入友好；③等价于给每个 token 的表示做标准化，稳定深层训练。
  【难度】中级　【考察点】归一化　【复习指引】回看本章"3. 整体架构"。

---

## 10. 本章小结

- 自注意力 = Q/K/V 三步：投影 → 缩放点积 → softmax 加权聚合，一步全局建模
- 多头注意力并行看多角度；位置编码注入顺序信息（RoPE 是现代主流）
- BERT（双向·理解）vs GPT（单向·生成）：2023 后 Decoder-only 成主流
- Hugging Face `Trainer` 让微调变成"填参数"，BERT 微调 IMDB 达 94%
- 复杂度 O(n²) 是长文本的瓶颈，优化靠稀疏/窗口注意力 + FlashAttention

下一章 [04-自然语言处理NLP.md](./04-自然语言处理NLP.md)，系统掌握 NLP 任务与工具。
