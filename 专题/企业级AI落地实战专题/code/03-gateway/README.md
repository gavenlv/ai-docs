# 03-gateway · 企业级 LLM 网关（第 03 章配套代码）

> 完整讲解见 [03-LLM应用工程化与成本治理.md](../../03-LLM应用工程化与成本治理.md)
> 演示版为**纯 Python 标准库实现，零第三方依赖**；没有 API Key 也能跑通全部功能（内置 Fake 供应商模拟调用/失败/流式/结构化输出）。

## 目录结构

```
03-gateway/
├── router.py          # 模型注册表 + 路由策略(成本/能力优先) + 降级链 + 简易熔断
├── rate_limiter.py    # 滑动窗口限流 + 令牌桶限流
├── prompt_manager.py  # Prompt 资产化: 注册/发版/渲染/回滚/变更审计
├── cost_tracker.py    # 成本统计看板(按模型/业务线) + 预算告警
├── gateway.py         # 统一网关: 鉴权→限流→缓存→路由→降级→校验→审计→成本
├── requirements.txt   # 零依赖(注释说明生产可选的第三方库)
└── README.md
```

## 快速开始（零配置）

```powershell
python gateway.py demo          # 一键演示完整请求链路
python router.py                # 单独演示路由/降级/熔断
python rate_limiter.py          # 单独演示限流
python prompt_manager.py        # 单独演示 Prompt 版本管理
python cost_tracker.py          # 单独演示成本看板
```

`demo` 依次演示：正常调用 → 缓存命中(usage=0) → 主模型宕机自动降级 → 结构化输出校验 → 限流拒绝(429) → 审计日志 → 成本看板与预算告警。

## HTTP 网关模式（标准库实现，可选）

```powershell
python gateway.py server        # 启动 http://localhost:8000
```

```powershell
# 健康检查
curl http://localhost:8000/health
# 调用(演示 Key: sk-demo-general / sk-demo-support / sk-demo-legal)
curl -X POST http://localhost:8000/v1/chat/completions -H "Content-Type: application/json" -d "{\"biz\":\"general\",\"api_key\":\"sk-demo-general\",\"variables\":{\"text\":\"你好\"}}"
```

## 接真实 API（生产）

1. 设置环境变量（安全铁律：Key 只进环境变量，绝不硬编码、绝不提交 git）：

   ```powershell
   $env:DEEPSEEK_API_KEY = "sk-你的key"
   $env:DASHSCOPE_API_KEY = "sk-你的qwen-key"   # 可选(备用厂商)
   ```

2. 安装真实调用 SDK：`pip install openai`；
3. 在 `gateway.py` 的 `_invoke_with_fallback` 中，把 `self.llm.complete(...)` 替换为对应厂商 SDK 调用（DeepSeek/Qwen 均为 OpenAI 兼容接口），保留外层重试/降级/审计/成本逻辑即可。

## 设计说明

- **缓存键**只含影响输出的字段（model/prompt/temperature/格式），且仅 `temperature=0` 时启用；
- **重试策略**：主模型失败 → 重试 1 次 → 降级链逐个尝试，最多 3 次尝试，避免重试风暴；
- **熔断**：连续失败 2 次熔断 30s，期间路由自动绕过，成功后自动恢复；
- **审计日志**：JSON 结构化（时间/业务线/用户/模型/延迟/usage/是否降级/是否缓存命中），生产建议落盘 JSON Lines 并接告警；
- **成本**：`单价(元/百万token) × token`，按业务线归属，80% 阈值预警、100% 建议熔断。

## 常见问题

- **`PermissionError: 无效 API Key`**：用错了演示 Key，或自定义 Key 未加入 `gateway.py` 的 `API_KEYS` 表；
- **`429 限流`**：`demo` 中故意连发 25 个请求触发限流，属预期演示；生产按业务线配额调大 `max_requests`；
- **想换模型单价**：改 `router.PROVIDERS`（路由用）与 `cost_tracker.PRICES`（计费用）两处即可。
