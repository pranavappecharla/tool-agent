# tool-agent

A command-line AI agent in plain Python that decides which tools to call, runs them, and answers with what it found.

```
$ python main.py "What is NVDA trading at and what would 12 shares cost?"
-> stock_quote({"symbol": "NVDA"})
   {"symbol": "NVDA", "price": 141.85, "previous_close": 141.22, "change_percent": 0.45, "currency": "USD"}
-> calculator({"expression": "12 * 141.85"})
   {"expression": "12 * 141.85", "result": 1702.2}
According to the live stock quote:

- NVDA is currently trading at $141.85 USD (+0.45% from previous close).
- At this price, 12 shares would cost $1,702.20 USD (calculated as $141.85 × 12).
```
*(a real run with Gemini on Dec 29, 2026; prices change)*

Web search, with the agent picking its own query:

```
$ python main.py "What's the latest news about UMass Amherst?"
-> web_search({"query": "UMass Amherst latest news 2026"})
   {"query": "UMass Amherst latest news 2026", "results": [{"title": "News & Events : UMass Amherst", ...
According to the UMass Amherst News Office, recent news from the university includes:

1. Two UMass Amherst faculty members—Qiangfei Xia (Riccio College of Engineering) and Kenneth Carter (polymer science and engineering)—were elected to the National Academy of Inventors 2026 Class of Fellows.
2. The university received the 2026 Mass Save Impact Award in recognition of its leadership in sustainable energy initiatives.
3. New UMass Amherst Seed Awards were launched to help turn food and agriculture innovations into real-world solutions.

These updates come directly from the official UMass Amherst News and Events archive.
```
*(a real run on Dec 29, 2026, with Tavily search)*

## How it works

```
question ──> model ──> wants tools? ──yes──> run each tool ──> add results ──┐
               ^                                                             │
               └─────────────────────────────────────────────────────────────┘
                              no ──> final answer
```

1. The conversation and a JSON schema for every tool go to the model.
2. If the model replies with tool calls, the agent runs them and appends each result as a `tool` message.
3. It loops until the model answers in plain text, with a cap of 8 steps. At the cap it asks the model to answer from what it has found so far.
4. If the model is slow or overloaded, the client retries with backoff, then switches to a fallback model (and to Groq if `GROQ_API_KEY` is set).

No agent framework: the loop is about 50 lines in [`agent/loop.py`](agent/loop.py), and the model client is a single HTTP request in [`agent/llm.py`](agent/llm.py). It works with any OpenAI-compatible API, so you can use a free Gemini or Groq key or a local Ollama model.

## Tools

| Tool | What it does |
|---|---|
| `calculator` | Exact arithmetic. Parses the expression with Python's `ast` module, so it never calls `eval()` |
| `stock_quote` | Latest price, previous close and % change (Yahoo Finance) |
| `web_search` | Top results (title, link, snippet) from DuckDuckGo with no key, or from Tavily if `TAVILY_API_KEY` is set |
| `fetch_page` | Reads a web page and returns its main text, so the agent can go past the snippet |
| `wiki_summary` | Short Wikipedia summary with a link |
| `current_time` | Current date and time in any timezone |
| `add_note` / `list_notes` | Save and read notes in a local JSON file |

Adding a tool means writing a function and its schema in [`agent/tools.py`](agent/tools.py).

## Run it

```bash
git clone https://github.com/pranavappecharla/tool-agent
cd tool-agent
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # then paste a free key from https://aistudio.google.com/apikey
python main.py            # interactive
python main.py "What time is it in Mumbai?"
```

## Tests

```bash
pytest -q
```

The loop tests use a fake model that replays scripted replies, so they run offline with no API key. The web tools are tested against saved HTML, so those run offline too. They cover multi-step tool use, several tool calls in one step, the step limit and malformed tool arguments. GitHub Actions runs them on every push.

## Next steps

- [x] Web search tool
- [ ] Remember past conversations between runs
- [ ] Streamlit web UI
