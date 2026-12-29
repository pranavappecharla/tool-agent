# tool-agent

A command-line AI agent in plain Python that decides which tools to call, runs them, and answers with what it found.

```
> What is NVDA trading at, and how much would 12 shares cost?
-> stock_quote({"symbol": "NVDA"})
   {"symbol": "NVDA", "price": 187.4, "previous_close": 185.1, "change_percent": 1.24, "currency": "USD"}
-> calculator({"expression": "187.4 * 12"})
   {"expression": "187.4 * 12", "result": 2248.8}
NVDA is at $187.40 (up 1.24% from the previous close, Yahoo Finance). 12 shares would cost $2,248.80.
```
*(example output; prices change)*

## How it works

```
question ──> model ──> wants tools? ──yes──> run each tool ──> add results ──┐
               ^                                                             │
               └─────────────────────────────────────────────────────────────┘
                              no ──> final answer
```

1. The conversation and a JSON schema for every tool go to the model.
2. If the model replies with tool calls, the agent runs them and appends each result as a `tool` message.
3. It loops until the model answers in plain text, with a cap of 8 steps so it can't run forever.

No agent framework: the loop is about 50 lines in [`agent/loop.py`](agent/loop.py), and the model client is a single HTTP request in [`agent/llm.py`](agent/llm.py). It works with any OpenAI-compatible API, so you can use a free Gemini or Groq key or a local Ollama model.

## Tools

| Tool | What it does |
|---|---|
| `calculator` | Exact arithmetic. Parses the expression with Python's `ast` module, so it never calls `eval()` |
| `stock_quote` | Latest price, previous close and % change (Yahoo Finance) |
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

The loop tests use a fake model that replays scripted replies, so they run offline with no API key. They cover multi-step tool use, several tool calls in one step, the step limit and malformed tool arguments. GitHub Actions runs them on every push.

## Next steps

- [ ] Web search tool
- [ ] Remember past conversations between runs
- [ ] Streamlit web UI
