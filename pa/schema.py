"""从 Python 函数签名自动生成 JSON Schema。

工具注册表的核心能力：开发者只写带类型标注的普通函数，
框架用 inspect + typing 推导出符合 OpenAI Function Calling
规范的 parameters schema，无需手写工具描述字典。
"""

import inspect
import types
import typing
from typing import Any, Literal, Union

_PRIMITIVE = {str: "string", int: "integer", float: "number", bool: "boolean"}


def type_to_schema(tp: Any) -> dict:
    """把单个类型标注转换为 JSON Schema 片段。无法识别时返回 {}（任意类型）。"""
    if tp is inspect.Parameter.empty or tp is Any or tp is None:
        return {}
    origin = typing.get_origin(tp)
    args = typing.get_args(tp)
    # Optional[X] / Union[X, Y]（含 3.10+ 的 X | Y 写法）
    if origin is Union or origin is types.UnionType:
        non_null = [a for a in args if a is not type(None)]
        if len(non_null) == 1:
            return type_to_schema(non_null[0])
        return {"anyOf": [type_to_schema(a) for a in non_null]}
    if origin is Literal:
        values = list(args)
        schema: dict = {"enum": values}
        if values and all(isinstance(v, str) for v in values):
            schema["type"] = "string"
        return schema
    if origin in (list, typing.List) or tp is list:
        return {"type": "array", "items": type_to_schema(args[0]) if args else {}}
    if origin in (dict, typing.Dict) or tp is dict:
        return {"type": "object"}
    if origin in (tuple, typing.Tuple) or tp is tuple:
        return {"type": "array"}
    if isinstance(tp, type) and tp in _PRIMITIVE:
        return {"type": _PRIMITIVE[tp]}
    return {}


def build_tool_schema(func) -> dict:
    """根据函数签名生成 parameters schema（type=object）。

    - 无默认值的参数进入 required；
    - 有默认值的参数把默认值写入 schema 的 default 字段；
    - 类型标注缺失时该参数不限制类型。
    """
    hints = typing.get_type_hints(func)
    sig = inspect.signature(func)
    properties: dict = {}
    required: list = []
    for name, param in sig.parameters.items():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        schema = type_to_schema(hints.get(name, param.annotation))
        if param.default is inspect.Parameter.empty:
            required.append(name)
        else:
            try:
                import json
                json.dumps(param.default)
                schema = dict(schema, default=param.default)
            except (TypeError, ValueError):
                pass
        properties[name] = schema
    return {"type": "object", "properties": properties, "required": required}


def first_line(doc: str | None) -> str:
    """取 docstring 首行作为工具描述。"""
    if not doc:
        return ""
    return doc.strip().splitlines()[0].strip()