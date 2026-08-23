# -*- coding: utf-8 -*-
"""企业级 LLM 网关（演示版，纯标准库，零第三方依赖）。

整合: 鉴权 / 限流 / 缓存 / 路由 / 降级 / 结构化校验 / 审计 / 成本统计。

设计要点:
- 没有 API Key 也能完整演示: 内置 FakeLLM 模拟模型调用
  (估算 token、模拟失败、流式逐块、结构化 JSON 输出);
- 有 Key 的生产接入: 在 `_call_real_model()` 处接入 openai 等 SDK,
  或部署后把 FakeLLM 替换为真实调用(见 README「接真实 API」);
- 全部功能可零配置演示: `python gateway.py demo`
- 可选 HTTP 服务(标准库): `python gateway.py server` 后
  POST /v1/chat/completions 体验「网关接口」形态。
"""
from __future__ import annotations

import json
import sys
import time
from typing import Any, Dict, Generator, List, Optional, Set

from cost_tracker import CostTracker
from prompt_manager import PromptManager
from rate_limiter import SlidingWindowLimiter
from router import Router

# --------------------------------------------------------------------------
# 1. 鉴权: API Key -> 业务线映射(演示用; 生产应存密钥服务并加密)
# --------------------------------------------------------------------------
API_KEYS: Dict[str, str] = {
    "sk-demo-support": "support",
    "sk-demo-legal":   "legal",
    "sk-demo-general": "general",
}


def estimate_tokens(text: str) -> int:
    """中文 1 字 ≈ 1.2 token 的粗估, 仅用于演示计费。"""
    return max(1, int(len(text) * 1.2))


# --------------------------------------------------------------------------
# 2. FakeLLM: 无 Key 时模拟模型调用(生产可替换为真实 API)
# --------------------------------------------------------------------------
class FakeLLM:
    """模拟供应商: 估算 token / 指定失败 / 流式 / 结构化输出。"""

    def __init__(self) -> None:
        self._fail_models: Set[str] = set()   # 显式标记「宕机」的模型

    def set_fail(self, model: str, fail: bool = True) -> None:
        if fail:
            self._fail_models.add(model)
        else:
            self._fail_models.discard(model)

    def complete(self, model: str, messages: List[Dict[str, str]],
                 temperature: float = 0.3, max_tokens: int = 512,
                 stream: bool = False,
                 response_format: Optional[Dict[str, Any]] = None,
                 ) -> Any:
        if model in self._fail_models:
            raise ConnectionError(f"{model} 模拟宕机/超时")
        # 模拟推理耗时
        time.sleep(0.05)
        user_text = " ".join(m["content"] for m in messages
                             if m["role"] in ("user", "system"))
        prompt_tokens = estimate_tokens(user_text)
        if response_format and response_format.get("type") == "json_object":
            content = json.dumps({"summary": f"（Fake）对「{user_text[:20]}」的要点总结",
                                  "points": 3}, ensure_ascii=False)
        else:
            content = f"（Fake {model}）已收到: {user_text[:40]}"
        completion_tokens = estimate_tokens(content)
        if stream:
            return self._stream(content, prompt_tokens, completion_tokens, model)
        return {"content": content, "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens, "model": model}

    @staticmethod
    def _stream(content: str, pt: int, ct: int, model: str
                ) -> Generator[Dict[str, Any], None, None]:
        """模拟 SSE 逐块: 按 2 字/块切分, 逐块 yield。"""
        for i in range(0, len(content), 2):
            time.sleep(0.01)
            yield {"delta": content[i:i + 2], "model": model}
        yield {"delta": "", "usage": {"prompt_tokens": pt,
                                      "completion_tokens": ct}}


# --------------------------------------------------------------------------
# 3. Gateway: 统一入口, 串联所有环节
# --------------------------------------------------------------------------
class Gateway:
    def __init__(self) -> None:
        self.router = Router()
        self.limiter = SlidingWindowLimiter(max_requests=20, window_seconds=60)
        self.pm = PromptManager()
        self.ct = CostTracker(monthly_budget=100.0, alert_threshold=0.8)
        self.llm = FakeLLM()
        self._cache: Dict[str, Dict[str, Any]] = {}
        self.audit_log: List[Dict[str, Any]] = []
        # 预置两个 Prompt 资产(见 3.5 节)
        self.pm.register("summarize",
                         "你是资深分析师。请对以下内容输出 3 条要点：\n{text}")
        self.pm.release("summarize")

    # ---- 缓存 ----
    def _cache_key(self, model: str, prompt: str, temperature: float,
                   response_format: Any) -> str:
        """缓存键只含影响输出的字段: model/prompt/temperature/格式。"""
        return json.dumps([model, prompt, temperature, response_format],
                          ensure_ascii=False)

    # ---- 主入口 ----
    def complete(self, biz: str, api_key: str, prompt_template: str = "summarize",
                 variables: Optional[Dict[str, str]] = None,
                 messages: Optional[List[Dict[str, str]]] = None,
                 model: Optional[str] = None, tags: Optional[Set[str]] = None,
                 prefer: str = "cost", temperature: float = 0.3,
                 max_tokens: int = 512, stream: bool = False,
                 response_format: Optional[Dict[str, Any]] = None,
                 use_cache: bool = True, user: str = "anonymous") -> Dict[str, Any]:
        t0 = time.time()

        # ① 鉴权: Key -> 业务线(校验归属)
        expected = API_KEYS.get(api_key)
        if expected is None:
            raise PermissionError("无效 API Key")
        if expected != biz:
            raise PermissionError(f"Key 不属于业务线 {biz}")

        # ② 限流
        ok, info = self.limiter.acquire(f"biz:{biz}")
        if not ok:
            raise RuntimeError(f"429 限流, {info['retry_after']}s 后重试")

        # ③ 渲染 prompt / 组装 messages
        if messages is None:
            text = self.pm.render(prompt_template, **(variables or {}))
            msgs = [{"role": "user", "content": text}]
        else:
            msgs = list(messages)
        prompt_text = "|".join(m["content"] for m in msgs)

        # ④ 路由选主模型(先路由, 缓存键才能基于真实模型)
        main = model or self.router.route(biz, tags=tags, prefer=prefer)
        if main is None:
            raise RuntimeError("无可用模型(全部熔断或白名单为空)")

        # ⑤ 缓存(仅 temperature=0 时安全)
        if use_cache and temperature == 0:
            ck = self._cache_key(main, prompt_text, temperature, response_format)
            if ck in self._cache:
                hit = self._cache[ck]
                print(f"[gateway] 缓存命中 (usage 计 0)")
                self._audit(biz, user, hit["model"], t0, usage=(0, 0),
                            cache_hit=True)
                return {**hit, "cache_hit": True, "latency_s": 0}

        # ⑥ 调用 + 1 次重试 + 降级链
        resp = self._invoke_with_fallback(biz, msgs, main, temperature,
                                          max_tokens, stream, response_format)
        latency = round(time.time() - t0, 3)

        # ⑦ 审计 + 成本
        self._audit(biz, user, resp["model"], t0,
                    usage=(resp["prompt_tokens"], resp["completion_tokens"]),
                    degraded=resp.get("degraded", False))
        self.ct.record(resp["model"], resp["prompt_tokens"],
                       resp["completion_tokens"], biz=biz)
        self.ct.alert_if_over()

        # ⑧ 回填缓存(键基于请求路由的主模型, 与查询一致)
        if use_cache and temperature == 0:
            self._cache[self._cache_key(main, prompt_text,
                                        temperature, response_format)] = resp
        return {**resp, "latency_s": latency, "biz": biz}

    def _invoke_with_fallback(self, biz: str, msgs: List[Dict[str, str]],
                              main: str, temperature: float, max_tokens: int,
                              stream: bool,
                              response_format: Optional[Dict[str, Any]],
                              ) -> Dict[str, Any]:
        """调用主模型, 失败→重试1次→降级链逐个尝试。"""
        chain = [main] + [m for m in self.router.fallback_chain(main)
                          if m != main]
        last_err: Optional[Exception] = None
        for attempt, m in enumerate(chain):
            if attempt > 2:            # 主 + 重试1 + 降级1, 上限 3 次尝试
                break
            try:
                raw = self.llm.complete(m, msgs, temperature, max_tokens,
                                        stream, response_format)
                self.router.mark_success(m)
                if stream:             # 流式: 直接透传生成器
                    return {"model": m, "stream": raw,
                            "prompt_tokens": 0, "completion_tokens": 0,
                            "degraded": attempt > 0}
                out = {"content": raw["content"], "model": m,
                       "prompt_tokens": raw["prompt_tokens"],
                       "completion_tokens": raw["completion_tokens"],
                       "degraded": attempt > 0}
                if response_format:
                    out["content"] = self._validate_json(
                        out["content"], m, msgs, temperature, max_tokens)
                return out
            except Exception as e:     # noqa: BLE001
                last_err = e
                self.router.mark_failure(m)
                print(f"[gateway] {m} 调用失败 → 尝试降级: {e}")
        raise RuntimeError(f"全部模型失败: {last_err}")

    def _validate_json(self, content: str, m: str,
                       msgs: List[Dict[str, str]], temperature: float,
                       max_tokens: int) -> str:
        """结构化输出校验: 解析失败/字段缺失 → 反喂错误重试 1 次。"""
        try:
            data = json.loads(content)
            if isinstance(data, dict) and data:   # 简单 Schema 检查: 非空对象
                return content
            raise ValueError("字段不符合 Schema")
        except (json.JSONDecodeError, ValueError) as e:
            print(f"[gateway] JSON 校验失败, 反喂模型纠错: {e}")
            retry_msgs = msgs + [
                {"role": "assistant", "content": content},
                {"role": "user",
                 "content": "输出不是合法 JSON 对象, 请只输出符合 Schema 的 JSON。"},
            ]
            fixed = self.llm.complete(m, retry_msgs, temperature, max_tokens,
                                      False, {"type": "json_object"})
            return fixed["content"]

    def _audit(self, biz: str, user: str, model: str, t0: float,
               usage=(0, 0), degraded: bool = False,
               cache_hit: bool = False) -> None:
        """审计日志: JSON 结构化, 敏感信息此处不入库。"""
        entry = {
            "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
            "biz": biz, "user": user, "model": model,
            "latency_s": round(time.time() - t0, 3),
            "prompt_tokens": usage[0], "completion_tokens": usage[1],
            "degraded": degraded, "cache_hit": cache_hit,
        }
        self.audit_log.append(entry)
        print(f"[audit] {json.dumps(entry, ensure_ascii=False)}")


# --------------------------------------------------------------------------
# 4. 演示 & HTTP 服务
# --------------------------------------------------------------------------
def demo() -> None:
    g = Gateway()
    print("=" * 64)
    print("企业级 LLM 网关一键演示 (Fake 模式, 无需 API Key)")
    print("=" * 64)

    print("\n[1] 正常调用 (support 业务线, summarize 模板, temperature=0.3)")
    r1 = g.complete("support", "sk-demo-support", variables={"text": "本月营收增长20%"})
    print(f"    → {r1['content']}")

    print("\n[2] 缓存命中 (temperature=0 且请求完全一致, usage 计 0)")
    g.complete("support", "sk-demo-support", temperature=0,
               variables={"text": "本月营收增长20%"})
    g.complete("support", "sk-demo-support", temperature=0,
               variables={"text": "本月营收增长20%"})

    print("\n[3] 主模型宕机 → 自动降级 (强制 qwen-max, 让其失败)")
    g.llm.set_fail("qwen-max")
    r3 = g.complete("legal", "sk-demo-legal", model="qwen-max",
                    variables={"text": "审阅这份合同"})
    print(f"    → 降级返回模型: {r3['model']}, degraded={r3['degraded']}")
    g.llm.set_fail("qwen-max", fail=False)

    print("\n[4] 结构化输出 + 校验 (response_format=json_object)")
    r4 = g.complete("general", "sk-demo-general", messages=[
        {"role": "user", "content": "总结今天会议"}],
        response_format={"type": "json_object"})
    print(f"    → {r4['content']}")

    print("\n[5] 限流拒绝 (连发 25 个请求, 超出 20 次/分钟)")
    for i in range(25):
        try:
            g.complete("support", "sk-demo-support",
                       variables={"text": f"测试{i}"}, temperature=0.3)
        except RuntimeError as e:
            print(f"    → 第{i + 1}个被拒: {e}")
            break

    print("\n[6] 审计日志(近 3 条)")
    for e in g.audit_log[-3:]:
        print(f"    {json.dumps(e, ensure_ascii=False)}")

    print("\n[7] 成本看板")
    g.ct.report()
    g.ct.alert_if_over()


# ---- 可选: 标准库 HTTP 网关(演示接口形态) ----
def run_server(port: int = 8000) -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    g = Gateway()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # 静默访问日志
            pass

        def _send(self, code: int, payload: Dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path == "/health":
                self._send(200, {"status": "ok"})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self._send(404, {"error": "not found"})
                return
            try:
                body = json.loads(self.rfile.read(
                    int(self.headers.get("Content-Length", 0))).decode("utf-8"))
                resp = g.complete(
                    biz=body.get("biz", "general"),
                    api_key=body.get("api_key", "sk-demo-general"),
                    variables=body.get("variables"),
                    messages=body.get("messages"),
                    model=body.get("model"),
                    tags=set(body.get("tags", [])) if body.get("tags") else None,
                    temperature=body.get("temperature", 0.3),
                    response_format=body.get("response_format"),
                )
                self._send(200, {"choices": [{"message": {"content": resp["content"]}}],
                                 "usage": {"total_tokens": resp["prompt_tokens"]
                                           + resp["completion_tokens"]}})
            except Exception as e:  # noqa: BLE001
                self._send(500, {"error": str(e)})

    print(f"HTTP 网关已启动: http://localhost:{port}/v1/chat/completions")
    print(f"示例: curl -X POST http://localhost:{port}/v1/chat/completions "
          f'-H "Content-Type: application/json" -d \'{{"biz":"general",'
          f'"api_key":"sk-demo-general","variables":{{"text":"你好"}}}}\'')
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "server":
        run_server()
    else:
        demo()
