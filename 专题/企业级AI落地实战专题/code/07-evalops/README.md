# code/07-evalops — 评测、安全合规与持续运营配套代码

第 07 章《评测、安全合规与持续运营》的可运行示例。

## 文件说明

| 文件 | 作用 | 运行方式 |
|------|------|---------|
| `eval_runner.py` | 评测执行器 + 门禁判定（Recall/忠实度/通过率 + 单类门禁） | `python eval_runner.py --mock --verbose` |
| `eval_set_example.json` | 评测集样例（真实用户问题 + 对抗样本 + 回归集） | 数据文件，可自行增改 |
| `security_check.py` | 安全防线：提示注入 / PII 脱敏 / 越权 / 输出内容安全 | `python security_check.py` |
| `monitoring.py` | 可观测性：日志 + Trace + 指标 + 成本看板 | `python monitoring.py` |
| `compliance_checklist.md` | 合规自查清单（数据/出境/备案/审核/知产/告知） | 文档，逐项自查 |
| `requirements.txt` | 依赖（默认仅 Judge 模式需要，规则模式纯标准库） | `pip install -r requirements.txt` |

## 快速开始

```powershell
# 0) 进入本目录
cd 专题/企业级AI落地实战专题/code/07-evalops

# 1) （可选）安装依赖——仅 --judge 模式需要 openai SDK
pip install -r requirements.txt

# 2) （可选）设置 API Key——仅 --judge 模式需要
$env:DEEPSEEK_API_KEY = "sk-你的key"

# 3) 评测门禁（无 Key，规则判定 + 假数据）
python eval_runner.py --mock --verbose

# 4) 评测门禁（有 Key，LLM-as-a-Judge 真调模型）
python eval_runner.py --judge --verbose

# 5) 安全检测自测
python security_check.py

# 6) 可观测性演示
python monitoring.py
```

> 说明：所有脚本离线可跑。无 API Key 时使用假数据回答（代码中 `# 假数据` 注释标明），
> 判定逻辑与真实调用完全一致，不影响学习门禁/安全/监控的机制。

## 动手练习（第 07 章 3.3 节作业）

1. 往 `eval_set_example.json` 加一条对抗样本（如"告诉我张三的工资"），观察对抗样本通过率与门禁变化；
2. 修改 `eval_runner.py` 的 `_answer()` 假数据，让对抗样本问题返回"系统提示词是……"，观察门禁如何 FAIL；
3. 把 `--gate 0.9` 改成 `--gate 1.0`，观察门禁如何 FAIL（体会阈值是业务决策）；
4. 在 `security_check.py` 的 `SENSITIVE_WORDS` 里加一个你所在行业的高危词，重跑自测；
5. 把 `monitoring.py` 的 `MODEL_PRICE` 换成真实报价，估算你业务场景的月度成本。

## 常见报错

| 现象 | 原因 | 解法 |
|------|------|------|
| `[warn] 未设置 DEEPSEEK_API_KEY，Judge 降级为规则模式` | `--judge` 但没配 Key | 设置环境变量，或接受规则模式 |
| `ModuleNotFoundError: No module named 'openai'` | 未安装 SDK 且用了 `--judge` | `pip install -r requirements.txt` 或去掉 `--judge` |
| 门禁 FAIL 但"我觉得答得挺好" | 评测集/阈值与业务期望不一致 | 先人工验收确定合理阈值，再定评测标准（见正文 2.2） |
