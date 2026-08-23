# 04-context-memory · 第 04 章配套代码：Context Engineering、Memory 与 Codebase RAG

目录结构：

```
04-context-memory/
├── context_budget.py      # 上下文预算管理：token 估算 + 优先级截断/摘要策略
├── short_term_memory.py   # 短期记忆（会话级）：滚动窗口 + 滚动摘要 + 关键事实抽取
├── long_term_memory.py    # 长期记忆（跨会话）：内置 n-gram 向量库（写入/召回/更新/持久化）
├── codebase_rag.py        # Codebase RAG：AST 切块 + 符号索引 + 双通道检索 + 跨文件问答
├── requirements.txt
└── README.md
```

## 环境准备

```powershell
pip install -r requirements.txt
$env:DEEPSEEK_API_KEY = "sk-你的key"   # 仅 LLM 摘要/事实抽取/问答需要；检索与预算演示不需要
```

> DeepSeek 目前**没有 embeddings 接口**，本目录内置轻量向量实现（字符 n-gram + TF-IDF + 余弦相似度），
> 不依赖任何外部 embedding API 即可运行。可选接入 OpenAI 兼容 embeddings（如 Qwen dashscope
> `text-embedding-v3`），见 `long_term_memory.py` 中 `OpenAICompatibleEmbeddings`。

## 运行方式

| 文件 | 命令 | 说明 |
|------|------|------|
| context_budget.py | `python context_budget.py` | 演示 4000 token 窗口的预算分配：System 超长裁剪、检索按分数择优、历史保留最近 + 摘要策略 |
| short_term_memory.py | `python short_term_memory.py` | 演示 5 轮对话在 2 回合窗口下滚动：旧轮次压成摘要、偏好/约束抽成关键事实 |
| long_term_memory.py | `python long_term_memory.py` | 演示写入 3 条记忆 → 召回 → 更新 → 失效 → JSON 跨会话恢复（生成 memory_demo.json） |
| codebase_rag.py | `python codebase_rag.py` | 索引本目录全部 .py → 切块 → 双通道检索演示；设了 Key 再追加 LLM 跨文件问答 |

## 预期效果

- `context_budget.py`：打印预算报告（各区块 token 占用、丢弃的检索条数/历史轮数）。
- `short_term_memory.py`：打印记忆统计（窗口轮数/摘要 token/事实条数）与追加到 System 的记忆文本。
- `long_term_memory.py`：打印"召回 → 更新 → 再召回"的分数变化，体现记忆覆盖生效。
- `codebase_rag.py`：打印索引块数与 3 组检索命中（文件 :: 符号 :: 行号 + 分数）。

## 常见问题

- **运行 long_term_memory.py 生成了 memory_demo.json**：正常，这是演示持久化的产物，可删除重建。
- **short_term_memory.py 报缺 DEEPSEEK_API_KEY**：默认 `use_llm=False` 走规则版不会报错；
  只有显式 `use_llm=True` 时才需要 Key，且失败会自动降级为规则版。
- **codebase_rag.py 检索不到**：默认索引本目录；改 `CodebaseIndex(root="你的目录")` 即可，
  会自动跳过 `__pycache__/.venv` 等目录。
- **想要更强的语义召回**：给 `MemoryStore(embeddings=OpenAICompatibleEmbeddings(...))` 传入
  OpenAI 兼容 embeddings 配置（DeepSeek 无此接口，请用 Qwen dashscope 或本地模型）。
