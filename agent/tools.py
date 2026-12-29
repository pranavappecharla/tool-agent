"""Tools the agent can call.

Each tool is a plain Python function plus a JSON schema that tells the model
what the tool does and which arguments it takes. The registry at the bottom
is what the agent loop uses to look tools up by name.
"""

import ast
import html
import json
import operator
import os
import re
from datetime import datetime
from html.parser import HTMLParser
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import requests

HTTP_TIMEOUT = 10
HEADERS = {"User-Agent": "tool-agent/0.1 (student project)"}
NOTES_FILE = os.environ.get("AGENT_NOTES_FILE", "notes.json")
# Search engines and many sites refuse requests that do not look like a browser.
BROWSER_HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
                  "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
    "Accept-Language": "en-US,en;q=0.9",
}
PAGE_CHAR_LIMIT = 4000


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


# ---------- web search ----------

def _clean(fragment: str) -> str:
    return html.unescape(re.sub(r"<[^>]+>", "", fragment)).strip()


def _real_url(href: str) -> str:
    """DuckDuckGo wraps result links as //duckduckgo.com/l/?uddg=<real url>."""
    if "uddg=" in href:
        return parse_qs(urlparse(href).query).get("uddg", [href])[0]
    return href if href.startswith("http") else "https:" + href


def parse_duckduckgo(page: str, max_results: int = 5) -> list:
    results = []
    # Each result is its own block, so a missing snippet can't shift the others.
    for block in re.split(r'<div[^>]*class="[^"]*\bresult\b', page)[1:]:
        link = re.search(r'class="result__a"[^>]*href="([^"]+)"[^>]*>(.*?)</a>', block, re.S)
        if not link:
            continue
        url = _real_url(html.unescape(link.group(1)))
        if "duckduckgo.com/y.js" in url:  # ads
            continue
        snippet = re.search(r'class="result__snippet"[^>]*>(.*?)</a>', block, re.S)
        results.append({"title": _clean(link.group(2)), "url": url,
                        "snippet": _clean(snippet.group(1)) if snippet else ""})
        if len(results) == max_results:
            break
    return results


def _tavily_search(query: str, max_results: int) -> list:
    key = os.environ["TAVILY_API_KEY"]
    r = requests.post("https://api.tavily.com/search", timeout=HTTP_TIMEOUT,
                      headers={"Authorization": f"Bearer {key}"},
                      json={"api_key": key, "query": query, "max_results": max_results})
    r.raise_for_status()
    return [{"title": x.get("title"), "url": x.get("url"), "snippet": (x.get("content") or "")[:300]}
            for x in r.json().get("results", [])]


def web_search(query: str, max_results: int = 5) -> dict:
    """Search the web. Uses Tavily if TAVILY_API_KEY is set, otherwise DuckDuckGo (no key needed)."""
    max_results = max(1, min(int(max_results), 10))
    results, problems = [], []
    if os.environ.get("TAVILY_API_KEY"):
        try:
            results = _tavily_search(query, max_results)
        except Exception as e:  # bad key, quota used up, network: fall back to DuckDuckGo
            problems.append(f"Tavily: {e}")
    if not results:
        try:
            r = requests.post("https://html.duckduckgo.com/html/", data={"q": query},
                              headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
            r.raise_for_status()
            results = parse_duckduckgo(r.text, max_results)
        except Exception as e:
            problems.append(f"DuckDuckGo: {e}")
    if not results and problems:
        return {"error": f"search failed for {query!r}: " + "; ".join(problems)}
    if not results:
        return {"error": f"no results for {query!r} (the search engine may be rate-limiting; "
                         "set TAVILY_API_KEY for a more reliable search)"}
    return {"query": query, "results": results}


# ---------- read a web page ----------

class _TextExtractor(HTMLParser):
    SKIP = {"script", "style", "noscript", "svg", "nav", "footer", "header", "form"}

    def __init__(self):
        super().__init__()
        self.parts, self.title, self._skip, self._in_title = [], "", 0, False

    def handle_starttag(self, tag, attrs):
        if tag in self.SKIP:
            self._skip += 1
        self._in_title = tag == "title"

    def handle_endtag(self, tag):
        if tag in self.SKIP and self._skip:
            self._skip -= 1
        self._in_title = False

    def handle_data(self, data):
        if self._in_title:
            self.title += data
        elif not self._skip and data.strip():
            self.parts.append(data.strip())


def html_to_text(page: str) -> tuple:
    parser = _TextExtractor()
    parser.feed(page)
    return parser.title.strip(), re.sub(r"\s+", " ", " ".join(parser.parts)).strip()


def fetch_page(url: str) -> dict:
    """Download a web page and return its readable text (first few thousand characters)."""
    if not url.startswith(("http://", "https://")):
        return {"error": "url must start with http:// or https://"}
    try:
        r = requests.get(url, headers=BROWSER_HEADERS, timeout=HTTP_TIMEOUT)
    except Exception as e:
        return {"error": f"could not open {url}: {e}"}
    if r.status_code in (401, 403, 429):
        return {"error": f"{url} blocks automated readers (HTTP {r.status_code}). "
                         "Use the search snippets instead, or try another result."}
    if r.status_code != 200:
        return {"error": f"could not open {url} (HTTP {r.status_code})"}
    if "html" not in r.headers.get("Content-Type", "html"):
        return {"error": f"{url} is not a web page ({r.headers.get('Content-Type')})"}
    title, text = html_to_text(r.text)
    return {"url": url, "title": title, "text": text[:PAGE_CHAR_LIMIT],
            "truncated": len(text) > PAGE_CHAR_LIMIT}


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
    "web_search": (web_search, _schema(
        "web_search", "Search the web for recent or specific information. Returns titles, URLs and snippets. "
        "Use fetch_page on a result when the snippet is not enough.",
        {"query": {"type": "string"},
         "max_results": {"type": "integer", "description": "1 to 10, default 5"}}, ["query"])),
    "fetch_page": (fetch_page, _schema(
        "fetch_page", "Read the text of a web page, e.g. a URL from web_search.",
        {"url": {"type": "string"}}, ["url"])),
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
