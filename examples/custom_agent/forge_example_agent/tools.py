"""Two plugin tools: one runs in the task container, one runs on the host."""
from __future__ import annotations

import ast
import operator
import shlex

from forge_rl.agents import ToolError, host_tool, sandbox_tool


@sandbox_tool
def search_code(pattern: str, path: str = ".") -> str:
    """Search files for a regular expression and return the matching lines with file names and line numbers.

    Args:
        pattern: Extended regular expression to look for.
        path: Directory or file to search, relative to the working directory.
    """
    if not pattern:
        raise ToolError("pattern must not be empty")
    return f"grep -rnE --binary-files=without-match -- {shlex.quote(pattern)} {shlex.quote(path)} | head -n 200"


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul, ast.Div: operator.truediv,
        ast.FloorDiv: operator.floordiv, ast.Mod: operator.mod, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def _eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        right = _eval(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ToolError("exponent too large")
        return _OPS[type(node.op)](_eval(node.left), right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ToolError("only numbers and + - * / // % ** are allowed")


@host_tool
def calculator(expression: str) -> str:
    """Evaluate an arithmetic expression exactly and return the result.

    Args:
        expression: Arithmetic with numbers, parentheses and + - * / // % **, for example `(17 + 5) * 3`.
    """
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except ToolError:
        raise
    except (SyntaxError, ZeroDivisionError, OverflowError) as exc:
        raise ToolError(str(exc)) from exc
