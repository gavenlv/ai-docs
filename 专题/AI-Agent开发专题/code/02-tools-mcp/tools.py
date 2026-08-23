# 专题/AI-Agent开发专题/code/02-tools-mcp/tools.py
"""装饰器式工具注册 + 自动 JSON Schema 生成。

用法：
    python tools.py
（无需 API Key，纯本地演示：注册 3 个工具并打印自动生成的 Schema）
"""
import inspect
import json
import re
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional, Union, get_args, get_origin
from zoneinfo import ZoneInfo


@dataclass
class Tool:
    """一个已注册的工具：元信息 + 可执行函数。"""

    name: str
    description: str
    parameters: Dict[str, Any]        # JSON Schema（OpenAI 格式的 parameters 字段）
    func: Callable
    needs_confirmation: bool = False  # 高危操作标记（3.5 工具安全演示用）

    def to_openai_schema(self) -> Dict[str, Any]:
        """转成 OpenAI Function Calling 需要的 schema 片段。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _py_type_to_json_schema(ann: Any, has_default: bool) -> Dict[str, Any]:
    """把 Python 类型标注映射为 JSON Schema type。

    支持 str / int / float / bool / list / Optional[X]；未标注的按 string 处理。
    """
    if ann is inspect.Parameter.empty:
        ann = str
    origin = get_origin(ann)
    # Optional[X] == Union[X, None]：去掉 None 分支
    if origin is Union and type(None) in get_args(ann):
        return _py_type_to_json_schema(get_args(ann)[0], has_default)
    if origin in (list, List):
        item = get_args(ann)[0] if get_args(ann) else str
        return {"type": "array", "items": _py_type_to_json_schema(item, True)}
    mapping = {str: "string", int: "integer", float: "number", bool: "boolean"}
    if ann in mapping:
        return {"type": mapping[ann]}
    return {"type": "string"}


def _generate_schema(func: Callable) -> Dict[str, Any]:
    """从函数签名生成 JSON Schema：无默认值的参数进 required。"""
    sig = inspect.signature(func)
    properties: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("self", "cls"):
            continue
        properties[pname] = _py_type_to_json_schema(
            param.annotation, param.default is not inspect.Parameter.empty)
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": properties, "required": required}


class ToolRegistry:
    """工具注册表：名称唯一，支持注册 / 查询 / 批量导出 schema。"""

    def __init__(self) -> None:
        self._tools: Dict[str, Tool] = {}

    def register(self, func: Callable, name: Optional[str] = None,
                 description: Optional[str] = None,
                 needs_confirmation: bool = False) -> Tool:
        tool_name = name or func.__name__
        if tool_name in self._tools:
            raise ValueError(f"工具名重复: {tool_name}")
        desc = description
        if not desc:  # 没写 description 时用 docstring 第一行
            doc = inspect.getdoc(func) or ""
            desc = doc.strip().splitlines()[0] if doc.strip() else tool_name
        tool = Tool(
            name=tool_name,
            description=desc,
            parameters=_generate_schema(func),
            func=func,
            needs_confirmation=needs_confirmation,
        )
        self._tools[tool_name] = tool
        return tool

    def get(self, name: str) -> Tool:
        if name not in self._tools:
            raise KeyError(f"工具不存在: {name}")
        return self._tools[name]

    def list_schemas(self) -> List[Dict[str, Any]]:
        """供 OpenAI Function Calling 使用的完整 tools 参数。"""
        return [t.to_openai_schema() for t in self._tools.values()]

    def names(self) -> List[str]:
        return list(self._tools.keys())


# 全局注册表：模块导入即创建，装饰器注册的入口
registry = ToolRegistry()


def tool(name: Optional[str] = None, description: Optional[str] = None,
         needs_confirmation: bool = False):
    """装饰器：把函数注册进全局 registry 并返回原函数。

    用法：
        @tool(description="查询天气")
        def get_weather(city: str) -> str: ...
    """

    def decorator(func: Callable) -> Callable:
        registry.register(func, name=name, description=description,
                          needs_confirmation=needs_confirmation)
        return func

    return decorator


# ---------- 示例工具 ----------

@tool(description="查询指定城市的实时天气（模拟数据）。unit 可选 celsius / fahrenheit。")
def get_weather(city: str, unit: str = "celsius") -> str:
    """查询指定城市的实时天气（模拟数据）。"""
    if unit not in ("celsius", "fahrenheit"):
        raise ValueError("unit 只能是 celsius 或 fahrenheit")
    table = {  # 真实场景应调用天气 API
        "北京": (18, "多云"),
        "上海": (24, "小雨"),
        "深圳": (30, "晴"),
    }
    temp, cond = table.get(city, (22, "晴"))
    if unit == "fahrenheit":
        temp = round(temp * 9 / 5 + 32)
    return json.dumps({"city": city, "temperature": temp, "unit": unit,
                       "condition": cond}, ensure_ascii=False)


@tool(description="安全地计算数学表达式，例如 '(3+5)*2'。只允许数字、四则运算与括号。")
def calculate(expression: str) -> str:
    """计算数学表达式（带字符白名单校验，见 3.5 工具安全）。"""
    if not re.fullmatch(r"[0-9+\-*/().\s]+", expression):
        raise ValueError("表达式含非法字符，只支持数字、+ - * / 与括号")
    try:
        return str(eval(expression, {"__builtins__": {}}, {}))
    except Exception as e:
        raise ValueError(f"表达式无法计算: {e}") from e


@tool(description="获取指定时区的当前时间。timezone 为 IANA 时区名，如 Asia/Shanghai、UTC。")
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """获取指定时区的当前时间。"""
    try:
        tz = ZoneInfo(timezone)
    except Exception:
        raise ValueError(f"未知时区: {timezone}")
    return datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S %Z")


if __name__ == "__main__":
    print("已注册工具:", registry.names())
    print()
    for schema in registry.list_schemas():
        print(json.dumps(schema, ensure_ascii=False, indent=2))
        print()
    print("调用示例: get_weather('北京') ->", get_weather("北京"))
