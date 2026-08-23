# 01 · 模型部署与 API 服务

> **本章目标**：掌握 FastAPI 服务化、Docker 容器化、vLLM/Ollama 本地推理、推理优化与生产监控
> **前置要求**：完成 13(01)、15(01) 模块（RAG 与应用开发框架）
> **预计时长**：5~7 天
> **配套代码**：`知识模块/16-模型部署与推理优化/code/09-deploy/`

---

## 1. 部署全景

```mermaid
flowchart LR
    A[训练好的模型] --> B{部署方式}
    B -->|自建| C[FastAPI 服务化]
    B -->|本地推理引擎| D[vLLM / Ollama]
    B -->|云平台| E[ModelScope / 华为云等]
    C --> F[Docker 容器化]
    D --> F
    F --> G[上线 + 监控]
```

| 方式 | 适用 | 特点 |
|------|------|------|
| API 调用（云厂商） | 起步/原型 | 零运维、按量计费 |
| Ollama（本地） | 本地/离线/学习 | 一行启动大模型 |
| vLLM（自建） | 生产高并发 | 吞吐最高、PagedAttention |
| FastAPI + ONNX | 中小模型（BERT/分类） | 轻量、可控 |

---

## 2. FastAPI：Python 服务标配

**为什么 FastAPI**：异步高性能（对标 Node.js 并发）、自动 OpenAPI 文档、Pydantic 类型校验、生态成熟。

```python
# 知识模块/16-模型部署与推理优化/code/09-deploy/app.py
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib, numpy as np

app = FastAPI(title="贷款违约预测 API")

# 启动时加载一次模型（常驻内存，勿在请求内加载！）
model = joblib.load("models/lr_model.pkl")
scaler = joblib.load("models/scaler.pkl")

class PredictReq(BaseModel):
    income: float      # 月收入
    debt_ratio: float  # 负债率
    history: int       # 历史逾期次数

class PredictResp(BaseModel):
    default_prob: float
    risk_level: str

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict", response_model=PredictResp)
def predict(req: PredictReq):
    x = scaler.transform([[req.income, req.debt_ratio, req.history]])
    prob = float(model.predict_proba(x)[0, 1])
    level = "高风险" if prob > 0.7 else ("中风险" if prob > 0.3 else "低风险")
    return PredictResp(default_prob=round(prob, 4), risk_level=level)
```

**启动**：`uvicorn app:app --host 0.0.0.0 --port 8000 --workers 4`
**测试**：浏览器打开 `http://localhost:8000/docs` 即得 Swagger 交互文档。

**最佳实践**：
- 模型在**模块加载时**加载一次（全局变量），不要每次请求加载
- 用 `--workers` 多进程 + `--reload` 仅开发
- 请求/响应用 Pydantic 模型约束，天然校验
- 加 `/health` 健康检查（k8s/负载均衡探活用）
- 错误处理：模型预测异常 → 500 并记录日志，不要泄漏堆栈

---

## 3. Docker 容器化

```dockerfile
# 知识模块/16-模型部署与推理优化/code/09-deploy/Dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
COPY . .
EXPOSE 8000
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "4"]
```

```bash
docker build -t loan-api .
docker run -d -p 8000:8000 --name loan-api --memory 2g loan-api
```

**为什么要 Docker**：环境一致性（本地=生产）、依赖隔离、一键部署、资源限制（`--memory`）、弹性伸缩。`requirements.txt` 锁版本：

```text
fastapi==0.115.0
uvicorn[standard]==0.30.0
pydantic==2.8.0
scikit-learn==1.5.0
joblib==1.4.0
```

---

## 4. 本地大模型推理：Ollama 与 vLLM

### 4.1 Ollama：一行启动本地模型

```bash
# 安装后
ollama pull qwen2.5:7b          # 拉取模型
ollama run qwen2.5:7b           # 交互对话
ollama serve                    # 启动服务（OpenAI 兼容 API: http://localhost:11434）

# 代码里用 OpenAI SDK 调本地模型（零改动！）
from openai import OpenAI
client = OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")
resp = client.chat.completions.create(
    model="qwen2.5:7b",
    messages=[{"role": "user", "content": "你好"}])
```

**适合**：学习、本地实验、离线场景、隐私敏感数据不出内网。

### 4.2 vLLM：生产级高吞吐推理

```bash
# 安装（需 GPU）
pip install vllm

# 启动 OpenAI 兼容服务
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --tensor-parallel-size 1 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.9 \
  --port 8000
```

**vLLM 核心技术**：
- **PagedAttention**：显存按页管理（类似操作系统分页），KV Cache 利用率近 100%（传统预留大量显存浪费）
- **连续批处理**（Continuous Batching）：请求动态进出 batch，吞吐提升 2~4 倍
- **前缀缓存**：相同前缀（System Prompt）复用 KV，多轮/Agent 场景省大量算力
- **量化支持**：GPTQ/AWQ 4bit 加载，显存减半

---

## 5. 推理优化三板斧

| 技术 | 原理 | 收益 |
|------|------|------|
| **量化**（INT8/INT4） | 权重压缩成低精度 | 显存 -75%、速度提升、精度损失 <1% |
| **蒸馏** | 大模型教小模型 | 模型缩小 10 倍、保留 90%+ 能力 |
| **KV Cache 优化** | 缓存历史计算的 Key/Value | 生成阶段不再重算 |
| 结构化剪枝 | 去掉冗余权重 | 模型变小变快 |
| 流式输出 | 边生成边返回 | 首 token 延迟体验优化 |

**量化工具**：`llama.cpp`（GGUF 格式）、`AutoGPTQ`、`bitsandbytes`。经验：7B 模型 4bit 量化后单张 24G 卡可跑、速度接近两倍。

---

## 6. 监控与线上问题

### 6.1 指标监控

| 指标 | 含义 | 工具 |
|------|------|------|
| 请求量/QPS | 吞吐与负载 | Prometheus + Grafana |
| 延迟（P50/P95/P99） | 体验与稳定性 | 同上 |
| 错误率 | 稳定性 | 同上 |
| Token 消耗 | 成本 | 自建计数 |
| 显存/CPU 使用率 | 资源 | nvidia-smi / Grafana |

### 6.2 LLM 特有监控

- **答案质量抽样**：随机抽 1% 请求人工/LLM 打质量分
- **幻觉率**：结合 RAG 引用校验
- **提示注入检测**：监控异常输入
- **成本告警**：按用户/功能维度统计 token 费用
- **数据漂移**：输入分布变化告警（特征漂移/话题漂移）

### 6.3 线上问题排查

| 症状 | 原因 | 排查 |
|------|------|------|
| 响应变慢 | 并发高/显存吃紧/模型长上下文 | 看 P99、KV 缓存命中率 |
| 偶发 500 | OOM / 超时 | 查日志栈、调 workers/超时 |
| 答案质量突然变差 | 模型更新/提示被改 | 版本管理 prompt 与模型，灰度发布 |
| 显存泄漏 | 长连接缓存 | 重启验证、限制 max-model-len |

---

## 7. 最佳实践

- **服务化三件套**：健康检查 + 限流（`slowapi`）+ 日志结构化
- **模型版本管理**：模型文件 + 预处理 pipeline + 代码同版本号，可回滚
- **灰度发布**：新模型先切 10% 流量，指标稳定再全量
- **连接复用**：HTTP 客户端用连接池；gRPC 更优（高吞吐）
- **预热**：服务启动后先跑一次推理"暖机"（加载 CUDA kernel/模型进显存）
- **容量规划**：按"峰值 QPS × 单请求耗时 × 并发系数"评估实例数

---

## 8. 适用与不适用场景

| 场景 | 部署方案 | 说明 |
|------|---------|------|
| 小模型分类/回归 | FastAPI + 单机 | 简单轻量 |
| 大模型自建服务 | vLLM（GPU 集群） | 高吞吐生产 |
| 本地/隐私场景 | Ollama 内网 | 数据不出网 |
| 起步/无运维 | 云 API | 最快上线 |
| 边缘/嵌入式 | 量化 + ONNX Runtime | 资源受限 |
| 无 GPU | ❌ vLLM 不可用 | CPU 用小模型/量化/云 API |

---

## 9. 自测题与面试题

### 动手自测

1. **把第 08 章的 RAG 问答封装成 FastAPI 接口**（POST /chat，输入问题返回答案+引用）。
   **答案**：在 `app.py` 中全局初始化 retriever 与 LLM，`/chat` 接收 `{"question": str}`，执行检索→生成→返回 `{"answer": ..., "sources": [...]}`；`uvicorn` 启动后 curl 测试。
   【复习指引】回看本章"2. FastAPI"与 07 章"5. 实操"。

2. **用 Docker 部署该 API，并验证 `docker run` 后接口可用**。
   **答案**：写 Dockerfile（COPY 代码 + 安装依赖 + CMD uvicorn）→ `docker build` → `docker run -p 8000:8000` → `curl localhost:8000/health` 返回 ok。注意模型文件 COPY 进镜像或挂载卷。
   【复习指引】回看本章"3. Docker"。

3. **用 vLLM 或 Ollama 本地起一个 Qwen2.5，用 OpenAI SDK 完成一次对话**。
   **答案**：Ollama：`ollama pull qwen2.5:7b && ollama serve`；代码 `OpenAI(base_url="http://localhost:11434/v1", api_key="ollama")` 调用。vLLM：`vllm serve` 后 base_url 指向 8000。两者都兼容 OpenAI SDK。
   【复习指引】回看本章"4. 本地推理"。

### 面试延伸

- **FastAPI 相比 Flask/Django 的优势？**
  **答案**：①**异步原生**——async/await 高并发（I/O 密集场景远超 Flask）；②**Pydantic 校验**——请求响应自动类型校验、文档化；③**自动 OpenAPI 文档**——/docs 即交互文档，前后端联调省事；④**性能**——基于 Starlette（异步 ASGI），对标 Node.js。Flask 简单但同步；Django 重（自带 ORM/Admin）适合全栈 CRUD。AI 服务场景 FastAPI 是事实标准。
  【难度】中级　【考察点】Web 框架选型　【复习指引】回看本章"2. FastAPI"。

- **什么是 KV Cache？为什么重要？**
  **答案**：生成阶段每生成一个 token，自注意力都要计算"当前 token 的 Q 与历史所有 token 的 K/V"——历史 K/V 每次重算浪费巨大。KV Cache 把已算过的 K/V 存下来复用：生成速度提升数倍、显存换速度。代价：显存占用随序列长度线性增长（vLLM 的 PagedAttention 就是为高效管理它）。长对话/长文档场景 KV Cache 优化收益最大。
  【难度】中级　【考察点】推理优化　【复习指引】回看本章"4.2 vLLM"与 03 章"自注意力"。

- **量化是什么？4bit 量化会影响效果吗？**
  **答案**：量化把权重从 FP16（16bit）压缩到 INT8/INT4：显存降 2~4 倍、速度提升、带宽需求降低。影响：4bit 量化（GPTQ/AWQ）在大多数任务上精度损失 <1%；但对需要精确数值的任务（数学推理）、极小模型，损失更明显。现代 7B 以上模型 4bit 量化的"性价比"极高，是单卡部署大模型的关键技术。
  【难度】中级　【考察点】量化　【复习指引】回看本章"5. 推理优化"。

- **P99 延迟怎么理解？为什么监控 P99 比 P50 重要？**
  **答案**：P99 表示"99% 的请求延迟低于该值"——反映**最差体验**（尾部延迟）；P50 是平均水平。监控 P99 重要的原因：①偶发慢请求被平均掩盖（P50 好看但用户遇到卡顿）；②尾部延迟常由热点、抖动、GC 引起，是稳定性风险信号；③SLA 通常按 P99 定义（如"P99 < 2s"）。调优目标是"压低尾巴"：连接池、缓存、超时与重试隔离慢路径。
  【难度】中级　【考察点】可观测性　【复习指引】回看本章"6. 监控"。

- **连续批处理（Continuous Batching）是什么？**
  **答案**：传统批处理：一批请求必须"同时开始同时结束"，长输出请求拖慢整批、空闲 GPU 浪费。连续批处理：请求**动态加入/离开** batch——某个请求生成完立即腾出显存给新请求，GPU 始终满载。效果：吞吐提升 2~4 倍、延迟更稳定。vLLM、TensorRT-LLM 的核心特性，也是"推理引擎"与朴素加载模型的本质区别。
  【难度】中级　【考察点】推理引擎　【复习指引】回看本章"4.2"。

- **模型上线后如何做灰度与回滚？**
  **答案**：①**版本化**——模型 + 代码 + 配置同版本标签（如 v1.2），可一键回滚；②**灰度**——按流量比例（10%→50%→100%）或按用户分组（内部→白名单→全量）逐步放量；③**对比**——新老模型影子模式（同一请求同时喂两版，只对用户返回新版）、A/B 看指标；④**护栏**——质量/延迟/错误率超阈值自动回滚到上一版；⑤**监控**——灰度期间密切看 P99、错误率、用户反馈。
  【难度】中级　【考察点】发布工程　【复习指引】回看本章"7. 最佳实践"。

---

## 10. 本章小结

- FastAPI + Docker 是 Python AI 服务的标配：模型常驻加载、健康检查、多 worker
- 本地推理：Ollama（学习/隐私）vs vLLM（生产高吞吐，PagedAttention + 连续批处理）
- 推理优化：量化（4bit 省 75% 显存）+ 蒸馏 + KV Cache
- 监控三件套：Prometheus 指标（QPS/延迟/错误率）+ 质量抽样 + 成本告警
- 发布纪律：版本化 + 灰度 + 可回滚
- 已能独立把任意模型/应用部署为生产级 API 服务

下一章 [10-中级综合实战.md](./10-中级综合实战.md)。
