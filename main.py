"""Command-line entry point.

    python main.py "What is NVDA trading at, and what is 15% of that?"
    python main.py            # interactive mode
"""

import argparse
import json
import os
import sys

from agent.llm import LLM
from agent.loop import Agent
from agent.plain import to_plain

DIM, CYAN, GREEN, RESET = "\033[2m", "\033[36m", "\033[32m", "\033[0m"


def load_dotenv(path=".env"):
    if not os.path.exists(path):
        return
    for line in open(path):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            # Accept KEY=value, KEY="value" and KEY='value'
            os.environ.setdefault(key.strip(), value.strip().strip("'\""))


def printer(show_steps: bool):
    def on_event(kind, data):
        if kind == "tool_call" and show_steps:
            print(f"{CYAN}-> {data['name']}({json.dumps(data['args'])}){RESET}")
        elif kind == "tool_result" and show_steps:
            text = json.dumps(data["result"])
            print(f"{DIM}   {text[:200]}{'...' if len(text) > 200 else ''}{RESET}")
        elif kind == "answer":
            print(f"{GREEN}{to_plain(data)}{RESET}\n")
    return on_event


def main():
    load_dotenv()
    parser = argparse.ArgumentParser(description="A command-line AI agent that uses tools.")
    parser.add_argument("question", nargs="*", help="ask one question and exit")
    parser.add_argument("--quiet", action="store_true", help="hide the tool calls")
    args = parser.parse_args()

    if not os.environ.get("LLM_API_KEY") and os.environ.get("LLM_PROVIDER", "gemini") != "ollama":
        sys.exit("Set LLM_API_KEY first (copy .env.example to .env).")

    model = LLM()
    model.on_retry = lambda msg: print(f"{DIM}   ({msg}){RESET}")
    agent = Agent(model, on_event=printer(not args.quiet))

    if args.question:
        try:
            agent.ask(" ".join(args.question))
        except RuntimeError as e:
            sys.exit(f"Error: {e}")
        return

    print("tool-agent: ask me anything. Type 'quit' to exit.\n")
    while True:
        try:
            q = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if q.lower() in {"quit", "exit"}:
            break
        if q:
            try:
                agent.ask(q)
            except RuntimeError as e:
                print(f"Error: {e}\n")


if __name__ == "__main__":
    main()
