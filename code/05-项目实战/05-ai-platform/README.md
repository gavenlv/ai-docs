# 项目 05 · 企业级 AI 中台（配套代码）

> 完整讲解见 [项目05-企业级AI中台.md](../../05-项目实战/项目05-企业级AI中台.md)
> 本节提供可运行骨架：模型网关（路由/降级/缓存）+ 评测门禁 + 成本中心

## 目录
```
05-ai-platform/
├── requirements.txt
├── gateway/
│   ├── server.py      # LiteLLM 网关封装（OpenAI 兼容接口）
│   ├── router.py      # 任务类型+难度 双维路由 + 降级
│   └── cache.py       # 语义缓存（业务线隔离）
├── prompt-mgr/        # Prompt 版本化/评审（PG 存储）
├── eval-gate/
│   └── gate.py        # 评测门禁（黄金集不达标阻断发布）
├── cost-center/       # 预算分配 + 阈值告警
└── observability/     # Langfuse 自托管接入配置
```

## 快速开始

```bash
pip install -r requirements.txt
docker compose up -d            # Redis + PG + Langfuse
python gateway/server.py        # 起网关（模拟业务接入）
python eval-gate/gate.py --model v2 --suite golden.json   # 发布前跑门禁
```

## 验收对照
- 2 个业务线接入，切换模型业务无感
- 语义缓存命中率 ≥15%，成本按业务线可查
- 评测门禁能真实阻断"更差版本"
- 模拟主模型故障 → 自动降级 + 告警

## 价值量化（答辩素材）
- 接入：4 套重复 → 1 套接口
- 成本：路由+缓存省 ≥30%
- 上线：新模型 2 周 → 1 天（灰度+门禁自动化）
