# 专题/AI-Agent开发专题/code/07-final-project/Dockerfile
# 企业知识助手 Agent · 容器化部署
#
# 构建（关键：构建上下文必须是整个 code/ 根，才能复制前 6 章代码，
#        agent.py 运行时通过 sys.path 复用 01~06 章模块）：
#   docker build -f code/07-final-project/Dockerfile -t knowledge-agent code/
#
# 运行（Key 通过环境变量注入，绝不写进镜像）：
#   docker run -p 8000:8000 -e DEEPSEEK_API_KEY=sk-你的key knowledge-agent

FROM python:3.11-slim

WORKDIR /srv

# 复制整个专题 code 目录（01~07 章，供 sys.path 复用）
COPY . /srv/code

WORKDIR /srv/code/07-final-project

RUN pip install --no-cache-dir -r requirements.txt

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
