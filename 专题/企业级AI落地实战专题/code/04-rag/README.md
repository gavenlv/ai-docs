# 04-rag · 企业级 RAG 落地骨架（第 04 章配套代码）

> 完整讲解见 [04-企业级RAG落地实战.md](../../04-企业级RAG落地实战.md)
> 纯 Python 标准库实现，**零第三方依赖、零外部服务**即可跑通 入库 → 切块 → 混合检索 → 重排 → 增量同步 → 评估 全流程（假数据内置）。

## 目录结构

```
04-rag/
├── chunker.py            # 切块: 固定+滑动 / 语义(段落) / 父子切块 + 权限元数据
├── hybrid_retriever.py   # 混合检索: BM25 + 向量(字符bigram) + RRF 融合 + 权限过滤
├── reranker.py           # 重排: 特征打分(词覆盖/长度/位置), Top50→Top5
├── kb_sync.py            # 增量同步: 按 hash+mtime 检测 新增/修改/删除
├── eval_rag.py           # RAG 评估: Recall@5 + Faithfulness(含 8 条示例评测集)
└── README.md
```

## 快速开始

```powershell
python chunker.py            # 三种切块策略对比 + 元数据
python hybrid_retriever.py   # BM25 / 向量 / RRF 融合 三路对比 + 权限过滤
python reranker.py           # 特征精排演示
python kb_sync.py            # 增量同步: 首轮全量 → 修改/新增/删除 → 增量
python eval_rag.py           # 评估报告: Recall@5 / Faithfulness
```

## 设计说明

- **切块**：生产推荐 `parent_child`（小块检索 + 父块生成 + 来源引用），所有块携带 `doc_id/title/section/perm/hash` 元数据；
- **检索**：两路召回（向量管语义、BM25 管精确词）→ RRF 融合（`1/(k+rank)`，与分数尺度无关）→ 权限过滤在检索层完成（元数据硬过滤，防越权）；
- **重排**：演示用特征打分；生产替换为 Cross-Encoder（如 bge-reranker）或 LLM 打分，`rerank()` 接口不变；
- **同步**：按文件 `hash + mtime` 增量检测，绝不每次全量重建；`kb_state.json` 记录指纹与块数，全量重建（`rebuild=True`）仅作月度校准；
- **评估**：Recall@5 管「检索是否命中 golden」，Faithfulness 管「答案是否被上下文支持」（逐句 bigram 重合率）；评测集 8 条含边界问题与知识库外问题，其中 1 条故意注入幻觉句用于演示忠实度检查。

## 接真实生产环境

| 组件 | 演示实现 | 生产替换 |
|------|---------|---------|
| 索引 | 内存 dict + bigram 特征 | Milvus / Qdrant / ES（向量 + 倒排 + 元数据过滤） |
| 向量 | 字符 bigram 计数（假向量） | 真实 embedding 模型（bge / text-embedding-3） |
| 重排 | 特征打分 | bge-reranker / LLM 打分 |
| 生成 | 拼接检索片段（fake） | 经本专题 03 章网关调用真实 LLM |
| 权限 | perm 标签过滤 | 与 IAM/SSO 打通的角色-资源映射 |

## 常见问题

- **检索不准**：先看切块是否切断了语义（换 `parent_child`），再看是否缺 BM25 一路（精确词问题）；
- **`ModuleNotFoundError`**：脚本须在 `04-rag/` 目录下运行（`eval_rag.py` 会 import 同目录 `hybrid_retriever`）；
- **权限越权**：权限过滤必须在检索层（`hybrid()` 的 `perms` 参数），不要等答案出来再过滤；
- **答案陈旧**：文档更新后跑一次 `kb_sync.sync(data_dir, state_file)` 增量入库，同时失效对应缓存。
