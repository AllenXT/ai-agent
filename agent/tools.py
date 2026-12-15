import ast
import operator
from datetime import datetime
from zoneinfo import ZoneInfo

from langchain_core.tools import tool

# @tool turns a function into a tool:
#   name        <- function name
#   description <- docstring (the model reads this to decide when to call it)
#   args schema <- type hints

_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.Mod: operator.mod,
    ast.USub: operator.neg, ast.UAdd: operator.pos,
}


def _eval(node):
    # Safe arithmetic only (no eval()).
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.left), _eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval(node.operand))
    raise ValueError("only numbers and + - * / ** % are allowed")


@tool
def calculate(expression: str) -> str:
    """Evaluate an arithmetic expression, e.g. "(3 + 5) * 12 / 4". Supports + - * / ** % and parentheses."""
    try:
        return str(_eval(ast.parse(expression, mode="eval").body))
    except Exception as e:
        return f"Error: {e}"  # returned to the model so it can retry


@tool
def get_current_time(timezone: str = "Asia/Shanghai") -> str:
    """Get the current date and time in an IANA timezone, e.g. "Asia/Shanghai" or "America/New_York"."""
    try:
        return datetime.now(ZoneInfo(timezone)).strftime("%Y-%m-%d %H:%M:%S %A")
    except Exception:
        return f"Unknown timezone: {timezone}"


NOTES = {
    "langchain": "LangChain: a library that wraps models, prompts and tool calling behind one interface.",
    "langgraph": "LangGraph: builds agent flows as a graph of state, nodes and edges; supports loops, memory, human approval.",
    "agent": "Agent: a program where the model decides which tools to call, and how many times, until the task is done.",
    "tool calling": "Tool calling: the model outputs 'call X with args Y'; your code runs it and sends the result back.",
}


@tool
def search_notes(keyword: str) -> str:
    """Search the user's personal study notes by keyword, e.g. langchain, langgraph, agent, tool calling."""
    kw = keyword.lower()
    hits = [v for k, v in NOTES.items() if kw in k or k in kw]
    return "\n".join(hits) if hits else f"No notes found for '{keyword}'."


ALL_TOOLS = [calculate, get_current_time, search_notes]
