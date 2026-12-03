"""内置工具：安全计算器、沙箱文件读写、知识检索、最终回答。

全部零第三方依赖、可离线运行：
- calculator 用 ast 白名单求值，拒绝任意代码执行；
- 文件工具限定在工作目录内，路径穿越直接拒绝；
- knowledge_search 复用 BM25 索引检索本地知识条目。
"""

import ast
import operator
from pathlib import Path

_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def safe_eval(expression: str) -> float:
    """ast 白名单求值：仅允许数字与四则/幂/取模运算。"""
    tree = ast.parse(expression, mode="eval")

    def walk(node):
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            return _BIN_OPS[type(node.op)](walk(node.left), walk(node.right))
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](walk(node.operand))
        raise ValueError(f"表达式含不允许的语法: {type(node).__name__}")

    return walk(tree)


def register_builtin_tools(registry, workspace: str | Path, knowledge=None) -> None:
    """注册内置工具。workspace 为文件沙箱根目录；knowledge 为可选 LongTermMemory。"""
    root = Path(workspace).resolve()
    root.mkdir(parents=True, exist_ok=True)

    def _resolve(path: str) -> Path:
        target = (root / path).resolve()
        if not target.is_relative_to(root):
            raise ValueError("路径越出工作目录沙箱")
        return target

    @registry.register
    def calculator(expression: str) -> float:
        """计算数学表达式，如 (128+72)*3/4，支持 + - * / // % **。"""
        return safe_eval(expression)

    @registry.register
    def write_file(path: str, content: str) -> str:
        """在工作目录内写文件（相对路径），返回写入结果。"""
        target = _resolve(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        return f"已写入 {path}（{len(content)} 字符）"

    @registry.register
    def read_file(path: str) -> str:
        """读取工作目录内的文件内容（相对路径）。"""
        target = _resolve(path)
        return target.read_text(encoding="utf-8")

    @registry.register
    def list_files() -> list:
        """列出工作目录内全部文件的相对路径。"""
        return sorted(p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file())

    @registry.register
    def final_answer(answer: str) -> str:
        """给出任务的最终回答并结束循环。"""
        return answer

    if knowledge is not None:
        @registry.register
        def knowledge_search(query: str, top_k: int = 3) -> list:
            """检索本地知识库（BM25），返回最相关的知识条目。"""
            return knowledge.search(query, top_k)