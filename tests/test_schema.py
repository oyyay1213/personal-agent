"""类型标注 → JSON Schema 测试。"""
from typing import Literal

from pa.schema import build_tool_schema, first_line, type_to_schema


def test_primitive_types():
    assert type_to_schema(str) == {"type": "string"}
    assert type_to_schema(int) == {"type": "integer"}
    assert type_to_schema(float) == {"type": "number"}
    assert type_to_schema(bool) == {"type": "boolean"}


def test_optional_union():
    assert type_to_schema(str | None) == {"type": "string"}
    schema = type_to_schema(int | str)
    assert schema == {"anyOf": [{"type": "integer"}, {"type": "string"}]}


def test_list_and_dict():
    assert type_to_schema(list[str]) == {"type": "array", "items": {"type": "string"}}
    assert type_to_schema(dict) == {"type": "object"}


def test_literal_enum():
    schema = type_to_schema(Literal["up", "down"])
    assert schema["enum"] == ["up", "down"]
    assert schema["type"] == "string"


def test_required_and_default():
    def func(a: str, b: int = 3, c: list | None = None):
        """示例工具。"""

    schema = build_tool_schema(func)
    assert schema["required"] == ["a"]
    assert schema["properties"]["b"]["default"] == 3
    assert schema["properties"]["c"]["type"] == "array"


def test_unknown_type_any():
    assert type_to_schema(object) == {}


def test_first_line_docstring():
    assert first_line("首行描述。\n第二行") == "首行描述。"
    assert first_line(None) == ""