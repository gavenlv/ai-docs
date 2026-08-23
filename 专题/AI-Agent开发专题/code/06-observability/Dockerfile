# 专题/AI-Agent开发专题/code/06-observability/Dockerfile
# 可观测 Gateway 镜像
#
# 构建（注意：构建上下文必须是 code/ 目录，因为 gateway_observable.py
# 通过 sys.path 复用 01-llm-gateway/llm_client.py）：
#   cd code
#   docker build -f 06-observability/Dockerfile -t agent-gateway:0.1 .
#
# 运行：
#   docker run --rm -p 8000:8000 -e DEEPSEEK_API_KEY=sk-你的key agent-gateway:0.1

FROM python:3.11-slim

WORKDIR /app

# 先复制依赖清单再装依赖：利用 Docker 层缓存，源码改动不触发重装
COPY 06-observability/requirements.txt /app/requirements.txt
RUN pip install --no-cache-dir -r /app/requirements.txt

# 复制代码（含 01-llm-gateway，供 sys.path 复用）
COPY 01-llm-gateway /app/01-llm-gateway
COPY 06-observability /app/06-observability

WORKDIR /app/06-observability

EXPOSE 8000

# 生产建议：多 worker（--workers 2~4）+ 反向代理（Nginx）挂 TLS；
# 单机多 worker 时内存限流不共享，需换 Redis 计数（见 README 常见问题）
CMD ["uvicorn", "gateway_observable:app", "--host", "0.0.0.0", "--port", "8000"]
