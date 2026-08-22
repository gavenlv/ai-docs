# code/02-中级 配套代码说明

与 [02-中级](../../02-中级/README-进入下一阶段.md) 各章一一对应。**所有代码请亲手运行后再进入下一章。**

| 目录 | 对应章节 | 内容 | 运行依赖 |
|------|---------|------|---------|
| `01-cnn/transfer_learning.py` | 01-卷积神经网络CNN | ResNet18 迁移学习猫狗分类 | torch, torchvision |
| `02-rnn/sentiment_lstm.py` | 02-循环神经网络 | LSTM IMDB 情感分析（~85%） | torch, datasets |
| `03-transformer/bert_sentiment.py` | 03-Transformer架构 | BERT 微调 IMDB（~93%） | transformers, datasets, accelerate |
| `04-nlp/semantic_search.py` | 04-自然语言处理NLP | bge 中文语义检索 + faiss | sentence-transformers, faiss-cpu |
| `07-rag/rag_demo.py` | 07-检索增强生成RAG | 完整 RAG（混合检索+重排+生成） | langchain 全家桶, jieba, rank_bm25 |
| `08-agent/function_calling.py` | 08-AI应用开发框架 | Function Calling 双工具调用 | openai |
| `09-deploy/` | 09-模型部署与API服务 | FastAPI 贷款预测服务 + Dockerfile | fastapi, uvicorn, scikit-learn |
| `10-final-project/` | 10-中级综合实战 | 企业制度问答机器人（端到端） | fastapi, langchain, sentence-transformers, jieba, openai |

## 快速开始

```bash
# 每个项目建议独立虚拟环境
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate

# 示例：运行语义检索
pip install sentence-transformers faiss-cpu
python 04-nlp/semantic_search.py
```

## 环境变量

- 所有调用大模型 API 的代码读取 `DEEPSEEK_API_KEY`（兼容任意 OpenAI 协议服务）：
  - Windows PowerShell: `$env:DEEPSEEK_API_KEY="sk-xxx"`
  - macOS/Linux: `export DEEPSEEK_API_KEY=sk-xxx`

## 注意事项

- 大模型相关代码（07/08/10）需联网并配置 API Key 才能完整运行
- 09-deploy 需先训练并导出模型（见第 1 阶段 08-初级综合实战），或替换为自己的模型
- 10-final-project 的 `data/rules/` 需放入你自己的制度文档（Markdown，按 `##` 章节组织效果最佳）
