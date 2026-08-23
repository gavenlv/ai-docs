# 第 04 章 · Context Engineering、Memory 与 Codebase RAG

> **本章目标**：解决 Agent 的"记不住、装不下"——把上下文窗口管好，给 Agent 装上短期/长期记忆，并让代码库 RAG 可用。
> **本章产出**：带记忆的会话 Agent + 代码库问答能力（四件可运行组件：预算管理、短期记忆、长期记忆、Codebase RAG）。
> **前置要求**：建议先完成第 01 章（LLMClient/Gateway）与第 03 章（Agent Loop）；本专题自包含，本章代码独立可运行。
> **预计时长**：4~6 天
> **配套代码**：`code/04-context-memory/`

---

## 1. 概念解析

### 1.1 为什么 Agent 会"记不住、装不下"

模型本身**没有任何记忆**：每次调用都是一次"失忆后的重新上岗"。而 Agent 一旦进入多轮对话、工具循环、跨会话使用，就会撞上三个问题：

1. **装不下（Context 溢出）**：上下文窗口固定（如 8K/32K/128K token），历史、检索、System、输出都在抢这同一块空间，越聊越长，最终超出窗口直接报错或"忘记开头"；
2. **这一轮记不住（短期遗忘）**：对话进行 20 轮后，模型只会看到最近几轮，早前确认的需求、用户偏好被挤出窗口；
3. **下一次会话记不住（长期遗忘）**：会话结束即清空，下次用户再来，Agent 不认识他了——"我上次说过喜欢用中文回答"。

对应三层解法，就是本章的四个主题：

| 层 | 解决什么 | 本章组件 |
|----|---------|---------|
| **Context Engineering** | 窗口装不下怎么办：预算分配、优先级、压缩 | `context_budget.py` |
| **短期记忆** | 会话内忘事：滚动窗口 + 摘要 + 关键事实 | `short_term_memory.py` |
| **长期记忆** | 跨会话遗忘：写入/召回/更新/失效 | `long_term_memory.py` |
| **Codebase RAG** | 代码库太大塞不进 Prompt：切块 + 检索 + 问答 | `codebase_rag.py` |

### 1.2 上下文窗口预算：Agent 的"办公桌"

上下文窗口像一张**固定大小的办公桌**：System 是岗位说明书（必须放在桌上）、检索片段是参考资料（只放最有用的几张）、历史是聊天记录（放最近的，更早的记成摘要）、输出是待写的回信（必须预留空位）。桌子就那么大，**预算思维**就是按优先级摆放：

```mermaid
flowchart LR
    W[上下文窗口<br/>total_budget] --> S[System<br/>角色与规则 常驻]
    W --> R[检索片段<br/>按相关度择优]
    W --> H[历史<br/>最近优先 + 摘要]
    W --> O[输出<br/>预留额度]
    R -- 装不下 --> R2[丢弃低相关片段]
    H -- 装不下 --> H2[丢弃最旧 + 滚动摘要]
    S -- 超长 --> S2[保留头尾 中略]
```

超长时的处理策略（按优先级排序）：

| 策略 | 做法 | 代价 |
|------|------|------|
| 截断 | 直接丢弃最旧的/最不相关的 | 信息永久丢失 |
| 摘要 | 把旧内容压缩成要点 | 细节丢失，摘要本身占 token |
| 检索替代 | 用 RAG 只取相关片段（第 04 章 3.4 / 主教程 RAG） | 需要索引与检索质量保障 |
| 分层窗口 | 全文→摘要→关键事实 三级漏斗 | 实现复杂 |

**关键认知**：截断是最后手段，不是第一手段。先砍"低价值内容"（不相关的检索片段、已确认无用的寒暄），再谈摘要；摘要也有成本，且摘要会引入"幻觉式丢失"——摘要里没写的细节，模型就真的"不知道"了。

### 1.3 压缩与滚动摘要

滚动摘要（Rolling Summary）是短期的标准做法：**窗口满了就把最旧的几轮压缩成一句摘要，替换掉原文**。摘要本身占的 token 远小于原文，且保留了"事件脉络"。

```mermaid
sequenceDiagram
    participant U as 用户
    participant A as Agent
    participant M as 记忆层
    U->>A: 第 N 轮提问
    A->>M: 窗口已满？检查
    alt 未满
        M-->>A: 追加原文
    else 已满
        M->>M: 最旧 2 轮 → 压缩成摘要
        M->>M: 抽取关键事实（偏好/约束）
        M-->>A: 摘要 + 事实 + 最近 N 轮
    end
    A->>A: 组装 Prompt 调用模型
    A-->>U: 回答
```

三个工程要点：
1. **摘要要"可拼接"**：每次滚动把新摘要追加到旧摘要后面，不能互相覆盖，否则早期脉络丢失；
2. **事实与摘要分开存**：摘要管"事件脉络"，事实管"用户偏好/约束/实体"——偏好类信息是跨摘要存活的（用户 20 轮前提的"我不要 Java"，摘要滚着滚着就没了，事实表要单独抓住它）；
3. **摘要粒度要控制**：摘要太粗（每 50 轮才滚一次）→ 中间细节全丢；太细（每 2 轮就滚）→ 摘要比原文还长，没意义。经验值：窗口满 60%~80% 时滚动，每次滚最旧的 10%~20%。

### 1.4 短期记忆 vs 长期记忆

| 维度 | 短期记忆（会话级） | 长期记忆（跨会话） |
|------|-------------------|-------------------|
| 生命周期 | 一次会话（几十分钟~几小时） | 天/周/月级，跨会话 |
| 载体 | 上下文窗口内的消息 + 摘要 | 记忆库（向量库/数据库/文件） |
| 写入 | 每轮追加；窗口满时滚动压缩 | 会话结束提炼，或对话中按需沉淀 |
| 检索 | 直接按时间顺序读 | 按相关性向量召回，注入 System Prompt |
| 刷新 | 摘要持续滚动拼接 | 记忆覆盖更新（update）、过期失效（forget） |
| 失败模式 | 超窗口报错、忘细节 | 召回不准、陈旧记忆误导 |

```mermaid
flowchart TB
    subgraph 会话内[短期记忆 - 上下文窗口内]
        W[最近 N 轮原文]
        SUM[滚动摘要]
        FACT[关键事实]
    end
    subgraph 跨会话[长期记忆 - 外部存储]
        DB[(记忆库 JSON/向量)]
    end
    U[用户对话] --> W
    W -- 溢出时 --> SUM
    U --> FACT
    FACT -- 提炼沉淀 --> DB
    DB -- 新会话启动召回 --> SYS[System Prompt 注入]
```

**一句话区分**：短期记忆 = "这次聊天里的事"，长期记忆 = "用户这个人/这个项目的事"。前者在窗口里管，后者在窗口外管、用的时候捞回来。

### 1.5 Codebase RAG：符号比文本更重要

普通 RAG 检索"语义相近的段落"，代码 RAG 检索"相关函数的**符号与结构**"。两者差异：

| 维度 | 普通 RAG（文档问答） | Codebase RAG |
|------|---------------------|--------------|
| 切块单位 | 自然段/固定长度 | 函数/类/方法（AST 感知，保留签名） |
| 最强检索信号 | 语义向量 | **符号命中**：函数名/类名/import |
| 上下文需要 | 段落前后文 | 文件路径 + 签名 + 调用关系 |
| 失败模式 | 召回语义相近但无关段落 | 召回同名函数/遗漏跨文件调用链 |
| 典型问题 | "合同里违约金怎么约定" | "谁负责解析配置文件"（命中 `parse_config`） |

**为什么符号比文本更重要**：问"谁负责解析配置文件"，文本向量最像的是"配置文件解析"大段注释所在的块，但真正该返回的是 `def parse_config()` 那个函数——它可能只有 5 行，文本相似度不高，可**符号精确命中**。所以代码索引必须同时建**符号表**（函数/类名 → 位置）与**内容向量**，检索时双通道融合打分。

---

## 2. 准备工作

### 2.1 环境变量（可选）

本章检索、预算、规则抽取**不依赖 LLM 也能跑**；只有三处需要 Key：
- `short_term_memory.py` 的 LLM 摘要/事实抽取（`use_llm=True`）；
- `codebase_rag.py` 的跨文件问答（`ask()`）。

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"   # 可选，用于 LLM 摘要与问答
```

### 2.2 安装依赖

```powershell
pip install -r requirements.txt
# 内容：openai>=1.30.0、pydantic>=2.6.0
```

> 说明：本章向量检索为**内置轻量实现**（字符 n-gram + TF-IDF + 余弦），不依赖向量数据库与 embedding API——因为 DeepSeek 暂无 embeddings 接口。需要更强语义时可选接 OpenAI 兼容 embeddings（见 3.3）。

### 2.3 目录约定

本章全部代码在 `code/04-context-memory/`，先看 `README.md`；四个组件同目录互相复用（`long_term_memory.NGramVectorizer` 被 `codebase_rag` 引用，`context_budget.estimate_tokens` 被 `short_term_memory` 引用）。

---

## 3. 实操案例

### 3.1 上下文预算管理（context_budget.py）

目标：把"办公桌思维"落地——给定窗口上限，按 `System > 检索 > 历史 > 输出` 优先级分配 token，超长自动截断/丢弃，并输出预算报告。完整代码见 `code/04-context-memory/context_budget.py`，核心如下：

```python
# code/04-context-memory/context_budget.py（核心）
import re

def estimate_tokens(text: str) -> int:
    """粗略估算：中文 1 字≈1.5 token，英文 1 词≈1.3 token（预算用，不求精确）。"""
    if not text:
        return 0
    zh = re.findall(r"[\u4e00-\u9fff]", text)
    en = re.findall(r"[A-Za-z0-9_]+", text)
    other = len(text) - len(zh) - sum(len(w) for w in en)
    return int(len(zh) * 1.5 + len(en) * 1.3 + other * 0.4)

class ContextBudget:
    """按优先级分配预算：System 常驻，检索择优，历史保最近，输出预留。"""

    def __init__(self, total_budget=8000, reserve_system=600, reserve_output=800):
        self.total_budget = total_budget
        self.reserve_system = reserve_system
        self.reserve_output = reserve_output

    def fit_system(self, system: str) -> str:
        if estimate_tokens(system) <= self.reserve_system:
            return system
        half = max(1, int(self.reserve_system / 1.5)) // 2
        return system[:half] + "\n...(中略)...\n" + system[-half:]   # 保留头尾

    def fit_retrieved(self, retrieved: list, max_tokens: int) -> list:
        picked, used = [], 0
        for item in sorted(retrieved, key=lambda x: x.get("score", 0), reverse=True):
            t = estimate_tokens(item["content"])
            if used + t > max_tokens and picked:
                break
            picked.append(item); used += t
        return picked

    def fit_history(self, history: list, max_tokens: int) -> list:
        picked, used = [], 0
        for msg in reversed(history):                      # 从最新往前装
            t = estimate_tokens(msg["content"])
            if used + t > max_tokens and picked:
                break
            picked.append(msg); used += t
        return list(reversed(picked))

    def pack(self, system="", history=None, retrieved=None, max_output=None) -> dict:
        history, retrieved = history or [], retrieved or []
        middle = self.total_budget - self.reserve_system - (max_output or self.reserve_output)
        return {
            "system": self.fit_system(system),
            "history": self.fit_history(history, int(middle * 0.5)),
            "retrieved": self.fit_retrieved(retrieved, int(middle * 0.5)),
            "report": {...},   # 各区块 token 占用 + 丢弃数量
        }
```

**运行**：

```powershell
python context_budget.py
```

**预期输出**（示例）：

```text
== 上下文预算报告 ==
total_budget: 4000
system: 597
retrieved: 1216
history: 1272
output_reserved: 800
dropped_retrieved: 4
dropped_history: 9
```

> 观察点：System 超长被"保留头尾"裁剪到 597 token；10 条检索只装进 6 条（按分数择优）；20 轮历史只保留 11 轮（最近优先）。这就是"预算思维"的可执行版本——**先量化，再取舍**。

### 3.2 短期记忆：滚动窗口 + 摘要 + 关键事实（short_term_memory.py）

目标：窗口内保留最近 N 轮原文；更早的轮次滚成摘要；偏好/约束抽成关键事实始终携带。完整代码见 `code/04-context-memory/short_term_memory.py`，核心如下：

```python
# code/04-context-memory/short_term_memory.py（核心）
import re, os
from openai import OpenAI

_PREFERENCE_PATTERNS = [
    r"(?:我|用户)(?:喜欢|不喜欢|偏爱|讨厌|希望|要求|坚持|习惯|需要)[^，。；,;]{2,30}",
    r"(?:记住|注意|以后|下次)[^，。；,;]{2,30}",
    r"(?:必须|禁止|千万别|一定不要)[^，。；,;]{2,30}",
]

def extract_facts_by_rules(text: str) -> list:
    """正则抽取"偏好/约束/身份"类事实：零依赖，开箱即用。"""
    facts = []
    for pat in _PREFERENCE_PATTERNS:
        for m in re.finditer(pat, text):
            f = m.group(0).strip()
            if len(f) >= 4 and f not in facts:
                facts.append(f)
    return facts[:10]

class ShortTermMemory:
    """短期记忆：滚动窗口 + 摘要 + 关键事实。"""

    def __init__(self, max_turns=6, use_llm=False):
        self.max_turns = max_turns     # 窗口内保留的回合数（1 回合 = 一问一答）
        self.turns = []                # 最近轮次，时间正序
        self.summary = ""              # 早期历史滚动摘要
        self.facts = []                # 全局关键事实

    def add(self, user_text: str, assistant_text: str) -> None:
        self.turns.append({"role": "user", "content": user_text})
        self.turns.append({"role": "assistant", "content": assistant_text})
        self._rollup_if_needed()

    def _rollup_if_needed(self) -> None:
        while len(self.turns) > self.max_turns * 2:      # 溢出则滚动
            oldest = self.turns[:2]
            del self.turns[:2]
            dialog = "\n".join(f"{m['role']}: {m['content']}" for m in oldest)
            for fact in extract_facts_by_rules(dialog):  # 1) 事实先抽走
                if fact not in self.facts:
                    self.facts.append(fact)
            q, a = oldest[0]["content"][:40], oldest[1]["content"][:40]
            self.summary += f"「{q}」→「{a}」。"          # 2) 摘要滚动拼接

    def system_prompt_extra(self) -> str:
        """追加到 System Prompt 的记忆文本。"""
        parts = []
        if self.summary:
            parts.append(f"早期对话摘要：{self.summary}")
        if self.facts:
            parts.append("关键事实：" + "；".join(dict.fromkeys(self.facts)))
        return "\n".join(parts)
```

> 规则版之外，同一文件提供 `extract_facts_with_llm()` / `summarize_with_llm()`：把 `use_llm=True` 即可走 DeepSeek 抽取，失败自动降级为规则版（没有 Key 也能跑）。

**运行**：

```powershell
python short_term_memory.py
```

**预期输出**（示例）：

```text
== 记忆统计 ==
window_turns: 2
summary_tokens: 92
facts: 3

== 附加到 System 的记忆文本 ==
早期对话摘要：「我叫小明，是一名后端开发工程师，正在做项目 alpha。」→「好的小明，项目 alpha 的部署方案我会重点关注。」；「部署我偏好用 Docker，不喜欢手动登录服务器操作。」→「明白，后续方案默认给 Docker Compose。」；……
关键事实：我叫小明，是一名后端开发工程师；部署我偏好用 Docker；数据库连接串千万不要写进代码里；以后上线前必须先跑一遍压测
```

> 观察点：窗口只有 2 回合，但 5 轮对话的偏好与约束全部留在了 `关键事实` 里——**事实表和摘要分开存**的价值就在这里：摘要滚掉了细节，事实仍存活。

### 3.3 长期记忆：内置轻量向量记忆库（long_term_memory.py）

目标：跨会话记忆——写入 → 召回 → 更新 → 失效，支持 JSON 持久化。**不依赖外部 embedding API**：内置字符 n-gram + TF-IDF + 余弦相似度的轻量向量实现（DeepSeek 暂无 embeddings 接口）；可选接入 OpenAI 兼容 embeddings 提升语义召回。完整代码见 `code/04-context-memory/long_term_memory.py`，核心如下：

```python
# code/04-context-memory/long_term_memory.py（核心：内置向量 + 记忆库）
import math, re
from collections import Counter

class NGramVectorizer:
    """字符 n-gram + TF-IDF 加权 + 余弦相似度：零外部依赖的轻量向量。"""

    def __init__(self, n=3):
        self.n, self.idf = n, {}

    def _grams(self, text: str) -> list:
        text = re.sub(r"\s+", "", text)
        if len(text) <= self.n:
            return [text] if text else []
        return [text[i:i + self.n] for i in range(len(text) - self.n + 1)]

    def fit(self, texts: list) -> "NGramVectorizer":
        df = Counter()
        for t in texts:
            df.update(set(self._grams(t)))
        n = max(len(texts), 1)
        self.idf = {g: math.log((1 + n) / (1 + c)) + 1.0 for g, c in df.items()}
        return self

    def transform(self, text: str) -> dict:
        tf = Counter(self._grams(text))
        return {g: tf[g] * self.idf.get(g, 1.0) for g in tf}

    @staticmethod
    def cosine(a: dict, b: dict) -> float:
        dot = sum(a[g] * b[g] for g in a if g in b)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0

class MemoryStore:
    """长期记忆库：写入 / 召回 / 更新 / 失效 / JSON 持久化。"""

    def add(self, content: str, tags=None) -> str:      # 写入
        ...
    def search(self, query: str, top_k=5) -> list:
        # 双通道：0.7 * 向量相似度 + 0.3 * 关键词重叠
        ...
    def update(self, mem_id: str, new_content: str) -> bool:   # 覆盖更新
        ...
    def forget(self, mem_id: str) -> bool:                     # 失效删除
        ...
    def save() / load(path) -> "MemoryStore":                  # JSON 持久化
        ...
```

可选 embeddings 接入（README 与源码均有说明）：DeepSeek 无 embeddings 接口，可配 Qwen 百炼 dashscope `text-embedding-v3` 或本地 embedding 服务：

```python
from long_term_memory import MemoryStore, OpenAICompatibleEmbeddings
import os

store = MemoryStore(
    path="memory.json",
    embeddings=OpenAICompatibleEmbeddings(
        base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
        api_key=os.environ["DASHSCOPE_API_KEY"],   # 需自行配置
        model="text-embedding-v3",
    ),
)
```

**运行**：

```powershell
python long_term_memory.py
```

**预期输出**（示例）：

```text
已写入 3 条记忆 → ...\memory_demo.json

== 召回：用户喜欢什么语言 ==
  [0.82] 用户喜欢用中文回复，代码注释一律写中文。
  [0.71] 用户小明喜欢 Python 和 FastAPI，讨厌 Java 的繁琐配置。

== 更新：项目 alpha 部署方式变了 ==
  [0.79] 项目 alpha 已迁移到 Kubernetes，镜像仓库 harbor。
  [0.45] 用户偏好用中文回复，代码注释一律写中文。

== 失效：删除一条记忆 ==
  剩余记忆条数： 2

== 跨会话恢复（load）后召回 ==
  [0.81] 项目 alpha 已迁移到 Kubernetes，镜像仓库 harbor。
```

> 观察点：更新后"部署方式"从 Docker 变成了 Kubernetes，旧内容被覆盖——**记忆要能刷新，否则陈旧记忆会误导 Agent**；`load()` 跨会话恢复，正是"用户下次再来还认识他"的实现。

### 3.4 Codebase RAG：切块 + 符号索引 + 双通道检索（codebase_rag.py）

目标：AST 感知切块（函数/类/模块），符号表 + 向量双通道检索，跨文件问答。完整代码见 `code/04-context-memory/codebase_rag.py`，核心如下：

```python
# code/04-context-memory/codebase_rag.py（核心：切块 + 双通道检索）
import ast
from dataclasses import dataclass
from pathlib import Path
from long_term_memory import NGramVectorizer   # 复用内置向量

@dataclass
class CodeChunk:
    file: str        # 相对路径
    symbol: str      # 函数/类名
    kind: str        # function / class / module
    start: int; end: int
    signature: str   # def/class 签名行
    content: str     # 代码原文

class PythonChunker:
    """用 AST 把 Python 文件切成函数/类/模块级代码块。"""

    def chunk_file(self, path: Path, root: Path) -> list:
        self._src = path.read_text(encoding="utf-8")
        tree = ast.parse(self._src)
        chunks, rel = [], str(path.relative_to(root)).replace("\\", "/")
        for node in tree.body:
            self._collect(node, chunks, rel)       # 递归收集函数/类/方法
        return chunks

class CodebaseIndex:
    """代码库索引：切块 + 符号表 + 向量化 + 双通道检索。"""

    def search(self, query: str, top_k=5) -> list:
        qv = self.vectorizer.transform(query)
        q_terms = set(re.findall(r"[a-z0-9_]+", query.lower()))
        scored = []
        for c in self.chunks:
            vec = self.vectorizer.cosine(qv, self.vectorizer.transform(c.content))
            sym = 1.0 if any(t in c.symbol.lower() for t in q_terms if len(t) >= 2) else 0.0
            body = set(re.sub(r"\W+", " ", c.content[:800]).lower().split())
            kw = min(len(body & q_terms) / 3, 1.0)
            scored.append((0.5 * vec + 0.3 * sym + 0.2 * kw, c))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored[:top_k]

def ask(index: CodebaseIndex, question: str, top_k=5) -> str:
    """跨文件问答：检索 top-k 块 → 组装上下文 → LLM 回答（需 DEEPSEEK_API_KEY）。"""
    context = "\n\n".join(f"--- {c.file} :: {c.symbol}\n{c.content}" for _, c in index.search(question, top_k))
    prompt = "基于检索到的代码片段回答，引用具体文件与函数名，没有就说明未找到。\n\n" + context + "\n\n问题：" + question
    return default_llm(prompt)
```

**运行**：

```powershell
python codebase_rag.py
```

**预期输出**（示例，检索本目录全部代码）：

```text
已索引 42 个代码块（目录：...\04-context-memory）

== 问题：上下文预算管理 ==
  [0.58] context_budget.py :: ContextBudget (38-108)
  [0.41] context_budget.py :: estimate_tokens (23-35)

== 问题：长期记忆写入和召回 ==
  [0.66] long_term_memory.py :: MemoryStore (153-226)
  [0.52] long_term_memory.py :: NGramVectorizer (54-86)

== 问题：代码怎么切块 ==
  [0.61] codebase_rag.py :: PythonChunker (66-104)
  [0.47] codebase_rag.py :: CodeChunk (53-63)
```

设置 Key 后追加 LLM 问答：

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"
python codebase_rag.py
```

**预期效果**：`== LLM 跨文件问答 ==` 下，模型基于检索到的 `ContextBudget.fit_history` 等片段回答"历史消息超长时怎么处理"，并引用具体函数名。**检索 + 生成的分工**：检索负责"把对的东西找出来"，生成负责"基于找到的东西讲清楚"——两边都重要，但检索质量决定回答质量的天花板。

---

## 4. 最佳实践

1. **预算先行，先量化再取舍**：任何 Agent 上线前先算一笔账——System 多少、历史多少、检索多少、输出留多少；用 `estimate_tokens` 类工具每轮实测，别等 400 错误才发现溢出；
2. **截断是最后手段**：先砍低价值内容（不相关检索片段、寒暄、已完成的中间步骤），再截断历史，最后才动 System；输出永远预留额度，防止"回答到一半被截断"；
3. **事实与摘要分开存**：摘要管事件脉络、事实表管偏好/约束/实体；偏好类信息跨摘要存活，摘要滚没了事实还在（3.2 的观察点）；
4. **记忆必须可更新、可失效**：只有写入没有更新 = 记忆越攒越陈旧（部署方式早变了 Agent 还按旧的说）；`update`/`forget` 是记忆系统的标配，不是可选项；
5. **向量检索不迷信外部 API**：短文本（记忆条目、代码块）用字符 n-gram + TF-IDF 就能有不错效果；先跑通内置实现再评估要不要上 embedding 服务，省成本也少一个依赖；
6. **代码切块按 AST，不按行数**：函数/类是最自然的检索单元，保留签名与文件路径；按固定行数切会把函数劈成两半，符号信息全丢；
7. **双通道打分**：代码 RAG 把"符号命中"作为强信号（0.3~0.5 权重），纯向量召回会漏掉短小但符号精确命中的函数；
8. **记忆内容要筛选**：不是每句话都值得记——写"事实、偏好、决定、待办"，不写寒暄和过程噪音；写错记忆比不写更糟（错误记忆会持续误导）。

---

## 5. 常见问题与避坑

| 问题 | 原因 | 解决 |
|------|------|------|
| 上下文超长直接报错（400 context length） | 历史/检索无上限追加 | 3.1 预算管理：每轮 pack 一次，超长截断+摘要 |
| 对话 20 轮后模型"忘"了开头需求 | 窗口内只装最近几轮，早前信息被挤掉 | 滚动摘要 + 关键事实表（3.2），需求/约束进事实表 |
| 摘要越滚越长，反而占满窗口 | 摘要粒度太细、只增不减 | 设摘要上限：超限时对摘要本身再压缩（二级滚动） |
| 记忆召回了"旧配置"误导回答 | 只写不更新，陈旧记忆存活 | `update()` 覆盖旧记忆；定期清理失效条目（3.3） |
| 代码检索命中大段注释/文档块 | 内容向量强、符号通道弱 | 提高符号命中权重；切块保留签名行（3.4） |
| 代码切块把函数切两半 | 按固定行数切块 | 用 AST 按函数/类切（PythonChunker），保留完整单元 |
| 问"谁负责解析配置"召回不到短函数 | 短函数文本相似度低 | 双通道检索：符号表精确命中 `parse_config`（3.4） |
| 没有 embedding API 用不了向量检索 | 误以为必须接外部 embedding | 内置 n-gram 向量即可跑（3.3）；DeepSeek 无 embeddings 接口 |
| 记忆库越来越脏（重复/过期/矛盾） | 无去重、无失效策略 | 写入前去重、更新覆盖、forget 过期；定期人工审查 |
| 中文摘要 token 比原文还高 | 中文 token 密度低、摘要太啰嗦 | 摘要压缩比目标 5:1~10:1；限制摘要 max_tokens |

---

## 6. 适用与不适用场景

### 上下文预算 + 记忆 + 代码 RAG 适用
- 多轮对话 Agent（客服、Copilot、写作助手）——短期记忆是标配
- 需要"记住用户"的产品（个性化助手、CRM 助手）——长期记忆
- 代码库问答 / 代码审查 / 自动改代码（必须 Codebase RAG）
- 长文档、多文档问答（检索替代全量塞入）

### 不适用 / 需要克制
- 一次性脚本、无状态单轮接口（加记忆层纯属过度设计）
- 超低延迟场景（记忆检索、向量计算有固定开销）
- 极简问答（FAQ 查表即可，RAG 是大炮打蚊子）
- 无持久化诉求的玩具 Demo（记忆落地要管存储、更新、失效，成本不低）

### 决策流程

```mermaid
flowchart TD
    A[Agent 需要管理上下文?] --> B{会多轮对话吗?}
    B -- 否 --> C[单轮直连模型即可<br/>无需记忆层]
    B -- 是 --> D{对话会超窗口吗?}
    D -- 否 --> E[直接传全部历史<br/>最简单]
    D -- 是 --> F[短期记忆<br/>滚动窗口+摘要+事实 3.2]
    F --> G{需要跨会话记住用户/项目吗?}
    G -- 是 --> H[长期记忆<br/>写入/召回/更新 3.3]
    G -- 否 --> I[够了]
    D -- 是(检索替代) --> J{要回答代码库问题吗?}
    J -- 是 --> K[Codebase RAG 3.4<br/>AST切块+符号检索]
    J -- 否 --> F
```

---

## 7. 自测题与面试题

**动手自测**：

1. **给 3.1 的 `ContextBudget` 加一个"摘要降级"分支**：当历史截断后仍超预算时，对最旧的已保留消息调用 `summarize_text()` 再放回，验证预算报告的变化
   **答案**：在 `pack()` 中：先 `fit_history`，若 `report["history"]` 仍超预算，则把 `his` 前若干条合并成一条摘要文本（`summarize_text`）替换原文，再重算 token；观察 `dropped_history` 减少、`history` token 下降。这演示了"截断 → 摘要"的完整优先级链。
   【复习指引】回看本章"3.1 上下文预算管理"与"1.2 超长处理策略表"。

2. **把 3.2 的规则版事实抽取换成 LLM 版跑一遍**，对比规则版漏掉了哪些事实
   **答案**：`ShortTermMemory(use_llm=True)` 并设置 `DEEPSEEK_API_KEY`；LLM 能抽取隐含偏好（如"上次优化过 Nginx 502"隐含"用户重视稳定性"），规则版只能命中显式句式。结论：规则版适合冷启动，LLM 版适合质量优先且可接受成本。
   【复习指引】回看本章"3.2 关键事实抽取（两种实现）"。

3. **给 3.3 的 `MemoryStore` 加"去重写入"**：内容相似度 >0.9 时不新增而是更新旧条目
   **答案**：`add()` 前先 `search(content, top_k=1)`，若命中分数 >0.9 则对该 id 调 `update()`；否则新增。这防止记忆库无限膨胀——真实系统里"重复记忆"是常见脏数据来源。
   【复习指引】回看本章"3.3 写入/召回/更新"与"4. 最佳实践第 4 条"。

4. **把 3.4 的 CodebaseIndex 指向你自己的项目目录**，问 3 个"谁负责 XX"类问题，观察符号命中的价值
   **答案**：`CodebaseIndex(root="你的项目路径").build()`；比较含符号命中（`def parse_xx`）与纯向量命中的 top-1 结果——通常符号命中更精准。再试问跨文件问题（"A 模块如何调用 B 模块的类"），体验 top-k 拼进上下文后的跨文件回答。
   【复习指引】回看本章"3.4 双通道检索"与"1.5 符号比文本更重要"。

**面试延伸（Agent 方向高频）**：

- **上下文窗口不够用怎么办？**
  **答案**：按优先级取舍：① 检索替代——RAG 只取相关片段；② 滚动摘要——旧轮次压缩成摘要，事实/偏好单独抽进事实表；③ 分层——System 常驻、检索择优、历史保最近、输出预留；④ 截断是最后手段。核心原则：先砍低价值内容，再压缩高价值内容，绝不压缩 System 的角色约束（会导致行为漂移）。
  【难度】中级　【考察点】Context Engineering　【复习指引】回看本章"1.2 预算分配"与"3.1"。

- **短期记忆和长期记忆有什么区别？各自怎么实现？**
  **答案**：短期=会话内，在窗口里管：最近 N 轮原文 + 滚动摘要 + 关键事实，随会话结束消失；长期=跨会话，在窗口外存：会话提炼写入记忆库（向量/JSON），新会话按相关性召回注入 System，支持更新/失效。工程上短期是"窗口管理问题"，长期是"存储 + 检索 + 生命周期问题"。
  【难度】中级　【考察点】记忆架构　【复习指引】回看本章"1.4 对比表"与"3.2/3.3"。

- **记忆里该写什么、不该写什么？写错了怎么办？**
  **答案**：该写——事实、用户偏好、约束、已确认决定、待办；不该写——寒暄、过程噪音、可变的一次性状态（如"刚才问了天气"）。写错比不写更糟：错误记忆持续误导每次会话。对策：写入前置信度过滤（模型自评/规则）、更新覆盖、过期失效、用户可删除（隐私合规）、定期人工抽查。
  【难度】中级　【考察点】记忆质量与安全　【复习指引】回看本章"4. 最佳实践第 8 条"与"3.3 更新/失效"。

- **代码 RAG 和普通 RAG 的检索有什么本质区别？**
  **答案**：代码的关键信息在**符号**（函数名/类名/参数/import）而不在自然语言语义，因此：① 切块按 AST（函数/类）而非行数；② 索引必须建符号表，符号精确命中是最强信号；③ 打分双通道融合（符号 + 向量），纯向量会漏短小但符号命中的函数；④ 上下文要带文件路径与签名，模型才能正确引用与组合跨文件信息。
  【难度】高级　【考察点】RAG 工程　【复习指引】回看本章"1.5 差异表"与"3.4"。

---

## 8. 本章小结

- 本章解决了 Agent 的"记不住、装不下"：**Context Engineering** 用预算思维管理窗口（先量化、再取舍），**短期记忆**用"最近原文 + 滚动摘要 + 关键事实"对抗会话内遗忘，**长期记忆**用内置轻量向量库实现跨会话"写入 → 召回 → 更新 → 失效"，**Codebase RAG** 用 AST 切块 + 符号/向量双通道检索支撑代码库问答；
- 四个组件同目录互相复用、独立可运行：不设 Key 也能演示全部检索与记忆逻辑，LLM 只用于"更准的摘要/抽取/问答"；
- 三条贯穿性认知：**截断是最后手段**、**事实与摘要分开存**、**记忆必须可更新可失效**——它们决定了记忆系统的上限。

**进入下一章前，你应该能**：给任意多轮 Agent 套上预算管理 + 短期记忆；把一个会遗忘的用户记忆库做成"写入/召回/更新/持久化"；对自己的代码库 5 分钟建起可问答的 RAG 索引。

下一章：[05-Multi-Agent与Agent-Eval.md](05-Multi-Agent与Agent-Eval.md) —— 让多个 Agent 协作，并学会量化"Agent 到底好不好"。

