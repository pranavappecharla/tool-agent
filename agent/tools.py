"""Tools the agent can call.

Each tool is a plain Python function plus a JSON schema that tells the model
what the tool does and which arguments it takes. The registry at the bottom
is what the agent loop uses to look tools up by name.
"""

import ast
import json
import operator
import os
from datetime import datetime
from zoneinfo import ZoneInfo

import requests

HTTP_TIMEOUT = 10
HEADERS = {"User-Agent": "tool-agent/0.1 (student project)"}
NOTES_FILE = os.environ.get("AGENT_NOTES_FILE", "notes.json")


# ---------- calculator ----------

_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.FloorDiv: operator.floordiv,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _eval_node(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        left, right = _eval_node(node.left), _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return _OPS[type(node.op)](left, right)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_eval_node(node.operand))
    raise ValueError("only numbers and + - * / ** % // are allowed")


def calculator(expression: str) -> dict:
    """Evaluate a math expression without using eval()."""
    try:
        tree = ast.parse(expression, mode="eval")
        value = _eval_node(tree.body)
        if isinstance(value, float):
            value = round(value, 10)  # hide float noise like 1702.1999999999998
        return {"expression": expression, "result": value}
    except (SyntaxError, ValueError, ZeroDivisionError) as e:
        return {"error": f"could not evaluate {expression!r}: {e}"}


# ---------- time ----------

def current_time(timezone: str = "America/New_York") -> dict:
    try:
        now = datetime.now(ZoneInfo(timezone))
    except Exception:
        return {"error": f"unknown timezone {timezone!r}"}
    return {"timezone": timezone, "time": now.strftime("%A %Y-%m-%d %H:%M")}


# ---------- stock quote ----------

def stock_quote(symbol: str) -> dict:
    """Latest price and previous close from Yahoo Finance's public chart endpoint."""
    symbol = symbol.upper().strip()
    url = f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
    try:
        r = requests.get(url, params={"range": "5d", "interval": "1d"}, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        meta = r.json()["chart"]["result"][0]["meta"]
    except Exception as e:
        return {"error": f"no quote for {symbol}: {e}"}
    price, prev = meta.get("regularMarketPrice"), meta.get("chartPreviousClose")
    change = round((price - prev) / prev * 100, 2) if price and prev else None
    return {"symbol": symbol, "price": price, "previous_close": prev,
            "change_percent": change, "currency": meta.get("currency")}


# ---------- wikipedia ----------

def wiki_summary(topic: str) -> dict:
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/" + requests.utils.quote(topic.replace(" ", "_"))
    try:
        r = requests.get(url, headers=HEADERS, timeout=HTTP_TIMEOUT)
        r.raise_for_status()
        data = r.json()
    except Exception as e:
        return {"error": f"no Wikipedia page for {topic!r}: {e}"}
    return {"title": data.get("title"), "summary": data.get("extract"),
            "url": data.get("content_urls", {}).get("desktop", {}).get("page")}


# ---------- notes ----------

def _load_notes() -> list:
    try:
        with open(NOTES_FILE) as f:
            return json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        return []


def add_note(text: str) -> dict:
    notes = _load_notes()
    notes.append({"text": text, "added": datetime.now().isoformat(timespec="seconds")})
    with open(NOTES_FILE, "w") as f:
        json.dump(notes, f, indent=2)
    return {"saved": text, "total_notes": len(notes)}


def list_notes() -> dict:
    return {"notes": _load_notes()}


# ---------- registry ----------

def _schema(name, description, properties=None, required=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties or {}, "required": required or []},
        },
    }


TOOLS = {
    "calculator": (calculator, _schema(
        "calculator", "Do exact arithmetic. Use this instead of doing math in your head.",
        {"expression": {"type": "string", "description": "e.g. (182.5 - 176.2) / 176.2 * 100"}}, ["expression"])),
    "current_time": (current_time, _schema(
        "current_time", "Get the current date and time in a timezone.",
        {"timezone": {"type": "string", "description": "IANA name, e.g. America/New_York or Asia/Kolkata"}})),
    "stock_quote": (stock_quote, _schema(
        "stock_quote", "Get the latest price, previous close and % change for a stock ticker.",
        {"symbol": {"type": "string", "description": "Ticker, e.g. NVDA"}}, ["symbol"])),
    "wiki_summary": (wiki_summary, _schema(
        "wiki_summary", "Get a short Wikipedia summary of a topic, with its URL.",
        {"topic": {"type": "string"}}, ["topic"])),
    "add_note": (add_note, _schema(
        "add_note", "Save a note to the user's notes file.",
        {"text": {"type": "string"}}, ["text"])),
    "list_notes": (list_notes, _schema("list_notes", "Read all saved notes.")),
}


def schemas() -> list:
    return [schema for _, schema in TOOLS.values()]


def run_tool(name: str, arguments: dict) -> dict:
    if name not in TOOLS:
        return {"error": f"unknown tool {name!r}"}
    fn, _ = TOOLS[name]
    try:
        return fn(**arguments)
    except TypeError as e:
        return {"error": f"bad arguments for {name}: {e}"}
