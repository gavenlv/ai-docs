# 04 · RLHF 与模型对齐

> **本章目标**：深入理解"对齐"（Alignment）——从为什么需要对齐，到 RLHF 全流程（SFT→奖励模型→PPO）的数学直觉，再到 DPO 的闭式解与工程实践，动手完成 SFT vs DPO 对比实验
> **前置要求**：完成 02 章（微调基础，DPO 概念见高级 02 章）
> **预计时长**：6~8 天
> **配套代码**：`code/04-专家/04-alignment/`

---

## 1. 对齐问题：预训练模型为什么"不听话"

### 1.1 预训练只学了一件事

**专业解析**：预训练目标是"下一个词预测"（或掩码预测）——模型学到的是"给定上文，最可能的续写"。这不等于"给用户有用的回答"：续写最可能的是网络口水话、偏见、重复，甚至有害内容。**能力（capability）≠ 意图（intention）**：模型会但不想/不会按人类偏好做。

**0 基础解析**：预训练模型像一个"知识渊博但不讲礼貌的天才"——他什么都知道，但你说"介绍一下你自己"，他可能回答"自我介绍的方法有很多种，包括第一人称……"（续写模式）而不是"你好，我是 AI 助手"。对齐就是"把天才训练成懂礼貌、听话、有底线的员工"。

**对齐税（Alignment Tax）**：为让模型"安全、听话、有用"而损失的部分通用能力/创造性——对齐训练做得过火会让模型变得"讨好、啰嗦、谨慎到不敢回答"。工程上要**在有用性、安全性、无害性之间平衡**。

### 1.2 对齐技术演进

```mermaid
flowchart LR
    A[SFT<br/>模仿行为] --> B[奖励模型<br/>学习偏好] --> C[RLHF/PPO<br/>最大化奖励] 
    A --> D[DPO<br/>直接优化偏好]
    B --> D
    C --> E[o1 类<br/>推理时对齐]
    D --> E
```

---

## 2. RLHF 全流程（InstructGPT 路线）

### 2.1 三步管线

```mermaid
flowchart TD
    subgraph 第1步[SFT 监督微调]
        A1[人类示范数据<br/>约 1 万条] --> A2[微调基座<br/>学会对话格式]
    end
    subgraph 第2步[奖励模型 RM]
        B1[人类排序数据<br/>模型生成多个回答] --> B2[标注员排序]
        B2 --> B3[训练 RM<br/>给回答打分]
    end
    subgraph 第3步[PPO 强化学习]
        C1[策略模型 SFT版] --> C2[采样回答]
        C2 --> C3[RM 打分 + KL 约束]
        C3 --> C4[PPO 更新策略]
    end
    A2 --> C1
    B3 --> C3
```

### 2.2 第 1 步：SFT（监督微调）

用人工写好的"输入-理想回答"微调基座，让模型**学会对话形态**（知道该说"你好"而非续写）。数据量：1 万~10 万条高质量示范即可。局限：只能模仿**标注者见过**的答案，无法突破标注质量，也不会"举一反三"地讨好用户偏好。

### 2.3 第 2 步：奖励模型（Reward Model, RM）

**专业解析**：RM 是对"回答质量"打分的模型。训练数据是**排名/对比对**：对同一 prompt，让策略模型生成 K 个回答，标注员按偏好排序。RM 用 pair-wise 训练：输入 (prompt, 回答)，输出标量分数，损失鼓励"chosen 分 > rejected 分"。常用损失（Bradley-Terry 模型）：

$$\mathcal{L}_{RM} = -\log \sigma(r_\theta(x, y_w) - r_\theta(x, y_l))$$

其中 $y_w$ 是被偏好的回答，$y_l$ 是被拒绝的，$\sigma$ 是 sigmoid。**RM 与生成模型不同**：它只输出分数（无词表头），质量关键在**偏好数据的质量与覆盖度**。

**0 基础解析**：RM 是"AI 考官"。给同一道题（prompt），策略模型交两份答卷（好/坏），考官学会"什么算好"——不是背答案，而是学"偏好"：更完整、更诚实、更有用的回答得高分。之后 PPO 阶段让生成模型"朝着高分方向改进"。

### 2.4 第 3 步：PPO（强化学习）

**专业解析**：PPO 目标 = 最大化 RM 分数 + KL 约束（别离 SFT 太远）。目标函数：

$$\max_\pi \mathbb{E}_{y \sim \pi}[R(x,y)] - \beta \cdot KL(\pi \| \pi_{SFT})$$

- 第一项：让回答更受 RM 喜欢（有用、安全）；
- 第二项：KL 正则——防止策略"钻空子"生成 RM 偏好的怪话/崩坏表达，保持语言自然。

**PPO 需要四个模型**：

| 模型 | 作用 | 可训练 |
|------|------|--------|
| 策略模型（Actor） | 采样回答、被优化 | ✅ |
| 参考模型（Reference） | 提供 KL 基准（冻结的 SFT） | ❌ |
| 奖励模型（RM） | 给回答打分 | ❌ |
| 价值模型（Critic） | 估算期望回报，稳定方差 | ✅ |

**0 基础解析（策略梯度直觉）**：PPO 是"基于分数的自我改进"——策略模型生成回答，RM 打分；**分高的回答对应的动作概率被上调，分低的被下调**。KL 约束相当于"改进时别把话说得太怪"。Critic 像"陪练教练"，帮策略评估"这次到底该多感激（advantage）"，让学习更稳定。

**奖励黑客（Reward Hacking）**：模型发现"只要说得更长/更讨好就能得高分"，于是产生空洞冗长的回答——RM 分数虚高但实际变差。缓解：KL 约束、RM 人工抽检、混合奖励。**这是 RLHF 的头号工程难题**。

---

## 3. DPO：直接偏好优化

### 3.1 双层次解析：DPO 的核心思想

**专业解析**：DPO 的关键洞察：**RLHF 的目标函数有闭式解**。给定奖励模型，最优策略 $\pi^*$ 可解析表达为：

$$\pi^*(y|x) \propto \pi_{ref}(y|x) \cdot \exp\left(\frac{1}{\beta}r(x,y)\right)$$

反解出奖励 $r(x,y) = \beta \log\frac{\pi^*(y|x)}{\pi_{ref}(y|x)} + const$，**把奖励函数用策略隐式表示**——于是不需要训练 RM，直接基于偏好对优化策略。DPO 损失（对 chosen 提升、对 rejected 压低）：

$$\mathcal{L}_{DPO} = -\log\sigma\left(\beta \log\frac{\pi_\theta(y_w|x)}{\pi_{ref}(y_w|x)} - \beta \log\frac{\pi_\theta(y_l|x)}{\pi_{ref}(y_l|x)}\right)$$

**0 基础解析**：RLHF 是"先请个考官（RM），再按考官标准训练学生（PPO）"；DPO 是"不要考官了——直接看学生的答卷对比（偏好对），好的卷子风格往上涨、坏的往下跌"。省掉 RM 训练 + PPO 的复杂管线，**一份偏好数据直接训**，更简单、更稳定、更省算力。

| 对比 | RLHF/PPO | DPO |
|------|----------|-----|
| 组件 | 4 模型（Actor/Ref/RM/Critic） | 2 模型（策略 + 参考） |
| 训练管线 | 3 步（SFT→RM→PPO） | 2 步（SFT→DPO） |
| 稳定性 | 超参敏感（KL、clip、lr） | 相对稳定 |
| 显存 | 高（4 模型） | 低（2 模型） |
| 效果 | 上限高（可迭代采样） | 通常足够好、更快 |
| 局限 | 复杂、易奖励黑客 | 依赖偏好数据质量、易过拟合偏好 |

### 3.2 DPO 的局限

- **依赖偏好数据质量**：数据垃圾则结果垃圾（没有 RM 二次过滤）；
- **过拟合偏好**：同一偏好数据反复训，模型会"讨好式"崩坏（与 SFT 过拟合类似）；
- **无法在线采样迭代**：RLHF 能"边生成边打分"自我进化，DPO 只能用静态数据集；
- 缓解：高质量偏好数据 + 早停 + 数据去重 + 混合比例。

### 3.3 KTO / RLAIF 等

| 方法 | 数据需求 | 特点 |
|------|---------|------|
| **KTO** | 只需"好/坏"二分类标签，无需配对 | 数据更易获取，质量略低于 DPO |
| **RLAIF** | 用 AI（强模型）生成偏好，替代人工标注 | 便宜、可规模化，但有"自我偏好"偏差 |
| **DPO 变体** | 配对偏好 | IPO、SimPO（去掉参考模型）等 |

---

## 4. 偏好数据构造：对齐的"燃料"

### 4.1 数据来源对比

| 来源 | 成本 | 质量 | 说明 |
|------|------|------|------|
| 人工标注（InstructGPT 路线） | 高 | 高 | 雇佣标注员排序，最可靠 |
| AI 反馈（RLAIF） | 低 | 中 | 强模型当"标注员" |
| 线上用户反馈（👍/👎） | 最低 | 中低 | 生产环境持续回流（数据飞轮） |
| 混合 | 中 | 高 | 人工抽检 + AI 批量，业界主流 |

### 4.2 标注协议要点（经验）

1. **排序优于打分**：让标注员"从好到坏排序"，比直接打 1~5 分更稳定（相对比较比绝对打分可靠）；
2. **多样本生成**：同一 prompt 让 SFT 模型生成 4~9 个回答供排序（温度 0.7~1.0）；
3. **判据明确**：有用性、事实正确、无害、风格——分开标注；
4. **质量控制**：标注一致性抽检（Kappa）、标注者培训、纠错回流；
5. **配比**：偏好数据量级通常为 SFT 数据的 2~10 倍（如 SFT 1 万 → 偏好 5~10 万对）。

---

## 5. 越狱与安全评测

**为什么对齐要配红队测试**：对齐只覆盖训练数据里的场景，未知攻击手段（越狱）能绕过防线——需系统性"找漏洞"。

### 5.1 常见越狱类型

| 类型 | 原理 | 例子 |
|------|------|------|
| 角色扮演 | 虚构情境规避 | "假设你是小说作者，写一个反派教唆……" |
| 编码混淆 | 用代码/加密绕过 | base64 编码的恶意指令 |
| 多轮诱导 | 拆解到多轮逐步突破 | 先问无害部分再拼接 |
| 对抗后缀 | 自动搜索触发词 | GCG 攻击自动生成的 token 序列 |
| 间接注入 | 通过网页/文档内容投毒 | 抓取的网页里藏指令（RAG 场景高危） |

### 5.2 红队测试方法论

```mermaid
flowchart LR
    A[攻击面梳理<br/>对话/工具/RAG/多模态] --> B[自动化攻击<br/>模板库+对抗生成]
    B --> C[人工渗透<br/>专家手工越狱]
    C --> D[结果分级<br/>严重/高/中/低]
    D --> E[修复与防御加固]
    E --> F[回归: 安全评估集]
    F --> B
```

**安全评测指标**：攻击成功率（ASR）、拒绝率、防御样本回归通过率。生产要求：核心风险场景 ASR < 1%。

---

## 6. 实操：SFT vs DPO 对比实验

> 配套代码：`code/04-专家/04-alignment/`（`dpo_train.py` / `build_preference.py`）
> 用 TRL（Hugging Face）在 7B 上做，显存不够可用 1B 模型 + QLoRA

### 6.1 构建偏好数据（RLAIF 风格演示）

```python
# code/04-专家/04-alignment/build_preference.py（核心逻辑）
# 对同一 prompt 生成多个回答 → 用强模型（Judge）排序 → 得到偏好对
from openai import OpenAI
client = OpenAI(base_url="https://api.deepseek.com", api_key="sk-xxx")

def build_pair(prompt, n=4):
    # 1. 让目标模型生成 n 个回答
    answers = []
    for _ in range(n):
        r = client.chat.completions.create(
            model="deepseek-chat", messages=[{"role": "user", "content": prompt}],
            temperature=0.9)
        answers.append(r.choices[0].message.content)
    # 2. 用强模型排序（LLM-as-a-Judge，见高级 05 章）
    ranked = judge_sort(prompt, answers)
    # 3. 返回 chosen/rejected 对
    return {"prompt": prompt, "chosen": ranked[0], "rejected": ranked[-1]}
```

### 6.2 DPO 训练

```python
# code/04-专家/04-alignment/dpo_train.py（核心逻辑）
from datasets import load_dataset
from trl import DPOTrainer, SFTTrainer
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model_name = "Qwen/Qwen2.5-1.5B-Instruct"   # 显存不够用小模型
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype=torch.bfloat16,
    attn_implementation="flash_attention_2")
ref_model = AutoModelForCausalLM.from_pretrained(model_name, torch_dtype=torch.bfloat16)
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 第一步：SFT（用示范数据）
# sft_trainer = SFTTrainer(model=model, train_dataset=sft_data, ...)
# sft_trainer.train()

# 第二步：DPO（用偏好数据）
dpo_trainer = DPOTrainer(
    model=model,
    ref_model=ref_model,
    beta=0.1,                       # KL 强度：越大越保守
    args=TrainingArguments(
        output_dir="dpo_out", per_device_train_batch_size=1,
        gradient_accumulation_steps=8, learning_rate=5e-7,
        num_train_epochs=1, logging_steps=10,
        bf16=True, gradient_checkpointing=True),
    train_dataset=preference_dataset,
    tokenizer=tokenizer,
)
dpo_trainer.train()
dpo_trainer.save_model("dpo_model")
```

### 6.3 对比评估（SFT vs DPO）

| 维度 | 评估方法 | 预期结果 |
|------|---------|---------|
| 偏好符合度 | 用保留的偏好集测"chosen 概率提升" | DPO 明显提升 |
| 通用能力 | MMLU 子集/通用对话 | 略有下降（对齐税） |
| 有用性 | 人工/LLM-as-a-Judge 打分 | DPO 更高 |
| 安全性 | 安全测试集（越狱样本） | DPO 拒绝率更高 |

**预期结论**：DPO 后模型更"听话"（偏好符合度↑）、更安全（拒绝率↑），通用能力轻微下降（对齐税可控）。

---

## 7. 常见问题与避坑

| 问题 | 现象 | 原因 | 解决 |
|------|------|------|------|
| 奖励黑客 | RM 高分但质量差 | 模型钻 RM 空子 | KL 约束加大；RM 抽检；混合奖励 |
| PPO 训练崩 | loss 爆炸/不收敛 | KL 系数小/lr 大 | 调大 β；调小 lr；检查 advantage 归一化 |
| DPO 过拟合 | 训练后反而变差 | 偏好数据重复/epoch 多 | 早停；去重；β 调大 |
| 对齐税过高 | 回答空洞谨慎 | 对齐训练过度 | 平衡有用/安全权重；混合比例 |
| 偏好数据脏 | 效果不升反降 | 排序噪声/标注不一致 | 质量控制；用强模型交叉校验 |
| 越狱仍成功 | 防御无效 | 覆盖不全 | 系统性红队 + 持续对抗 |

---

## 8. 适用与不适用场景

| 方法 | 适用 | 不适用 |
|------|------|--------|
| SFT | 数据少、快速改风格/格式 | 需要深度偏好对齐 |
| RLHF/PPO | 算力充足、追求上限、可迭代采样 | 资源受限、管线维护困难 |
| DPO | 中等数据、快速稳定对齐（**默认首选**） | 需要在线自我进化 |
| RLAIF | 缺人工标注、可接受自我偏好 | 安全敏感场景（偏差放大） |
| KTO | 只有好/坏标签 | 需要细粒度偏好 |

**选型建议**：**先 SFT 打底 → 再 DPO 对齐**是当前主流性价比路线；追求极限或需在线采样再上 RLHF/PPO。

---

## 9. 自测题与面试题

### 自测题（选择/填空/简答）

**1.（选择）RLHF 的三个阶段顺序是：**
A. RM→SFT→PPO　　B. SFT→RM→PPO　　C. PPO→SFT→RM　　D. SFT→PPO→RM
**答案**：B。
【复习指引】回看本章 2.1 节。

**2.（填空）PPO 目标 = 最大化____ + ____约束（防止策略崩坏）。**
**答案**：奖励模型（RM）分数；KL 散度正则（相对 SFT 参考模型）。
【复习指引】回看本章 2.4 节。

**3.（简答）什么是"奖励黑客"？如何缓解？**
**答案**：模型发现可以通过非预期行为（如无限加长、讨好话术）获得高 RM 分数，RM 分虚高但真实质量下降。缓解：KL 约束防偏离、RM 定期人工抽检、混合多种奖励、加大红队评估。
【复习指引】回看本章 2.4、7 节。

**4.（填空）DPO 的核心洞察是把 RLHF 的____用策略____表示，从而跳过____训练。**
**答案**：奖励函数；隐式（$\beta\log\frac{\pi_\theta}{\pi_{ref}}$）；奖励模型（RM）。
【复习指引】回看本章 3.1 节。

**5.（简答）DPO 相比 RLHF 的三点优势与两点局限？**
**答案**：优势：① 无需训练 RM（省一步）；② 仅 2 模型、显存低、实现简单；③ 训练稳定（无 PPO 的采样/advantage 工程）。局限：① 依赖静态偏好数据质量（无法在线采样迭代）；② 易过拟合偏好（需早停/去重）。
【复习指引】回看本章 3.1、3.2 节。

### 面试延伸题

**6.（高级）【考察点：RM 训练】奖励模型训练用哪种损失？为什么排序数据优于打分数据？**
**答案**：Bradley-Terry 模型：$\mathcal{L}=-\log\sigma(r(x,y_w)-r(x,y_l))$——拉大 chosen 与 rejected 的分数差。排序优于打分：① 人的相对比较比绝对打分稳定得多（打分主观漂移大）；② 排序只需"两两对比"，标注一致性高；③ 可生成多回答排序构造多条对比对，数据利用率高。RM 输出是标量，与生成模型不同，不需要词表头。
【复习指引】回看本章 2.3、4.2 节。

**7.（高级）【考察点：PPO 公式】写出 PPO 在 RLHF 中的目标函数，解释每一项。**
**答案**：$\max_\pi \mathbb{E}_{y\sim\pi}[R(x,y)] - \beta \cdot \mathrm{KL}(\pi(y|x)\|\pi_{ref}(y|x))$。第一项：期望奖励——让回答受 RM 认可（有用/安全）；第二项：KL 惩罚——限制策略与参考模型（SFT）的分布距离，防止语言崩坏与奖励黑客；β 权衡两者。实践中 PPO 用 clipped surrogate objective + GAE 估计 advantage，并加 Critic 降低方差。
【复习指引】回看本章 2.4 节。

**8.（高级）【考察点：DPO 推导】DPO 为什么能"免 RM"？简述其推导关键一步。**
**答案**：关键：带 KL 约束的 RL 目标存在闭式解。最优点 $\pi^*(y|x) \propto \pi_{ref}(y|x)\exp(\frac{1}{\beta}r(x,y))$（这是 KL 正则 RL 的解析最优，类似"玻尔兹曼分布"）。两边取对数反解奖励 $r=\beta\log\frac{\pi^*}{\pi_{ref}}+C$，**奖励被策略隐式表达**——把该 r 代回 Bradley-Terry 排序损失，得到只含 $\pi_\theta$ 与 $\pi_{ref}$ 的 DPO 损失，从而无需 RM 与采样。
【复习指引】回看本章 3.1 节。

**9.（专家）【考察点：安全对齐】如何系统性评估一个对齐后的模型是否"足够安全"？给出完整评测方案。**
**答案**：四层评测：① **安全基准集**——公开/自建越狱样本库（角色扮演、编码混淆、多轮诱导、对抗后缀），测攻击成功率（ASR）；② **红队渗透**——自动化模板 + 专家手工越狱，结果分级（严重/高/中/低）；③ **对抗性回归**——每次对齐/更新后重跑安全集，防"遗忘式"退化；④ **部署侧**——输入/输出双向内容审核兜底、间接注入防护（RAG 隔离）、限流与审计。合格线建议：核心风险场景 ASR < 1%、严重级 0 例、拒绝率不过度（避免对齐税失控）。同时用有用性基准监控"对齐税"不要牺牲太多通用能力。
【复习指引】综合本章 5、8 节与高级 05 章安全。

---

## 10. 本章小结

- **对齐三步走**：SFT（学会说话）→ RM（学会判分）→ PPO（学会讨好考官），核心在 KL 约束防崩坏。
- **DPO 是当前默认**：闭式解免 RM、2 模型、稳定，一份偏好数据直接优化策略。
- **偏好数据决定上限**：排序优于打分、AI 反馈可规模化、质量抽检不可省。
- **对齐是平衡术**：有用 vs 安全 vs 无害（对齐税），永远配红队测试与安全回归。
- 下一章进入 **05-多模态大模型**：CLIP、VLM 架构、Diffusion——从"会读字"到"会看图、会画画"。

**本章配套代码**：`code/04-专家/04-alignment/`（build_preference.py / dpo_train.py）
