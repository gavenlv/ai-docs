# 项目 01 · 智能知识库问答系统（配套代码）

> 完整讲解见 [项目01-智能知识库问答系统.md](../../05-项目实战/项目01-智能知识库问答系统.md)
> 本节提供可运行骨架：入库 → 检索 → 问答 → 评估

## 目录
```
01-knowledge-base/
├── requirements.txt
├── docker-compose.yml      # Milvus + 服务
├── src/
│   ├── ingest.py           # 文档解析 + 父子切块 + 入库
│   ├── retrieve.py         # 混合检索(BM25+向量) + RRF + Rerank
│   ├── qa.py               # 问答编排（改写 → 检索 → 生成 → 引用）
│   └── main.py             # FastAPI 接口
└── eval/
    └── evaluate_ragas.py   # RAGAS 评估
```

## 快速开始

```bash
pip install -r requirements.txt
docker compose up -d        # 启动 Milvus
python src/ingest.py        # 解析 docs/ 入库
uvicorn src.main:app --reload
# 调用：curl -X POST localhost:8000/qa -d '{"question":"报销流程是什么？"}'
```

## 评估（RAGAS 三指标）

```bash
python eval/evaluate_ragas.py --testset eval/testset.json
# 输出：Faithfulness / Context Recall / Answer Relevance
```

## 里程碑验收对照
- M1：`ingest.py` 能入库，Milvus 能查回相关片段
- M2：`qa.py` 返回带来源的答案
- M3：混合检索后 Recall 对比表（纯向量 vs 混合）达标
