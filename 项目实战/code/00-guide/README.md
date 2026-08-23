# 00-guide 项目方法论文档（配套 05-项目实战/00 导论）

## 项目目录标准模板（新建项目直接复制）

```
project/
├── README.md          # 项目简介 + 架构图 + 快速开始（必须）
├── requirements.txt   # 依赖锁版本
├── .env.example       # 环境变量模板（不含真实密钥）
├── data/              # 数据与预处理脚本
├── src/               # 源代码（模块化）
├── tests/             # 冒烟测试（主流程）
├── eval/              # 评估脚本 + 测试集 + 结果报告
└── docs/              # 设计文档 + 复盘
```

## 里程碑模板（M0~M5）

| 里程碑 | 内容 | 验收标准（可验证产出） |
|--------|------|---------------------|
| M0 需求澄清 | 用户故事 + 非功能需求 + 红线 | 需求清单确认 |
| M1 技术验证 | 最核心 1 个风险点跑通 | Demo 可行 |
| M2 MVP | 主流程闭环 | 主路径 100% 跑通 |
| M3 优化 | 指标提升 | 关键指标达标 |
| M4 完善 | 边界 + 监控 + 文档 | 可交付他人运行 |
| M5 答辩 | 复盘 + 答辩问题 | 能讲清每个决策 |

## 可复现性自检命令

```bash
# 提交前必跑：换一个干净的临时目录验证
git clone <repo> /tmp/test-run && cd /tmp/test-run
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # 填入测试密钥
bash run.sh            # 一键启动/运行
# 通过 = 可交付
```
