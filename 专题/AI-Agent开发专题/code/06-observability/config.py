# 专题/AI-Agent开发专题/code/06-observability/config.py
"""配置管理：环境变量 + Pydantic Settings 风格，Key 不落库。

设计要点：
- 所有可调参数集中在一个配置模型（AppConfig），启动时从环境变量读取并校验；
- API Key 不进入配置模型（避免被序列化、打进日志、提交 git），
  由使用方通过 os.environ 按需读取（见 AppConfig.api_key()）；
- 配置错误时启动即失败（fail fast），而不是运行到一半才报错。

用法：
    $env:AGENT_LOG_LEVEL = "DEBUG"
    $env:AGENT_RATE_LIMIT_PER_MIN = "120"
    python config.py
"""
import os

from pydantic import BaseModel, ValidationError

# 厂商 -> 环境变量名映射（与第 01 章 llm_client.py 的 PROVIDERS 对齐）
_ENV_BY_PROVIDER = {
    "deepseek": "DEEPSEEK_API_KEY",
    "qwen": "DASHSCOPE_API_KEY",
    "openai": "OPENAI_API_KEY",
}


class AppConfig(BaseModel):
    """应用配置模型（Pydantic v2：字段校验 + 类型转换）。"""

    # ---- 模型 ----
    provider: str = "deepseek"          # 默认厂商
    model: str = "deepseek-chat"        # 默认模型
    fallback_provider: str = "qwen"     # 降级厂商（设为空串可禁用降级）
    temperature: float = 0.3
    max_tokens: int = 1024
    timeout_s: float = 60.0
    max_retries: int = 2

    # ---- 日志 ----
    log_level: str = "INFO"             # DEBUG / INFO / WARN / ERROR
    log_dir: str = "logs"               # 日志目录（空串 = 仅输出到 stdout）

    # ---- 限流（内存滑动窗口，单实例演示；多实例用 Redis 等共享存储）----
    rate_limit_per_min: int = 60        # 每 IP/用户每分钟最大请求数

    # ---- 审计 ----
    audit_enabled: bool = True          # 是否记录审计日志

    # ---- 服务 ----
    host: str = "0.0.0.0"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "AppConfig":
        """从环境变量构造配置（前缀 AGENT_，缺省用默认值）。"""
        return cls(
            provider=os.environ.get("AGENT_PROVIDER", "deepseek"),
            model=os.environ.get("AGENT_MODEL", "deepseek-chat"),
            fallback_provider=os.environ.get("AGENT_FALLBACK_PROVIDER", "qwen"),
            temperature=float(os.environ.get("AGENT_TEMPERATURE", "0.3")),
            max_tokens=int(os.environ.get("AGENT_MAX_TOKENS", "1024")),
            timeout_s=float(os.environ.get("AGENT_TIMEOUT_S", "60")),
            max_retries=int(os.environ.get("AGENT_MAX_RETRIES", "2")),
            log_level=os.environ.get("AGENT_LOG_LEVEL", "INFO").upper(),
            log_dir=os.environ.get("AGENT_LOG_DIR", "logs"),
            rate_limit_per_min=int(os.environ.get("AGENT_RATE_LIMIT_PER_MIN", "60")),
            audit_enabled=os.environ.get("AGENT_AUDIT_ENABLED", "true").lower()
            in ("1", "true", "yes"),
            host=os.environ.get("AGENT_HOST", "0.0.0.0"),
            port=int(os.environ.get("AGENT_PORT", "8000")),
        )

    def api_key(self) -> str:
        """读取 API Key（不落库：不进配置模型、不打日志、不写入任何文件）。"""
        env = _ENV_BY_PROVIDER.get(self.provider, "DEEPSEEK_API_KEY")
        key = os.environ.get(env)
        if not key:
            raise RuntimeError(f"缺少环境变量 {env}")
        return key


def load_config() -> AppConfig:
    """加载配置；校验失败时抛出带可读信息的异常（fail fast）。"""
    try:
        return AppConfig.from_env()
    except (ValidationError, ValueError) as e:
        raise RuntimeError(f"配置错误，请检查环境变量: {e}") from e


if __name__ == "__main__":
    cfg = load_config()
    print("当前配置（不含任何密钥）：")
    for k, v in cfg.model_dump().items():
        print(f"  {k} = {v}")
    has_key = bool(os.environ.get(_ENV_BY_PROVIDER.get(cfg.provider, "DEEPSEEK_API_KEY")))
    print("API Key 状态：", "已设置" if has_key else "未设置（运行前请设置环境变量）")
