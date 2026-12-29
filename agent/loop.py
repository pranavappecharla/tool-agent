"""The agent loop.

1. Send the conversation plus the list of tools to the model.
2. If the model asks for tools, run each one and add the results to the conversation.
3. Repeat until the model answers in plain text, or we hit MAX_STEPS.
"""

import json
from datetime import datetime

from . import tools as toolbox

MAX_STEPS = 8

SYSTEM_PROMPT = (
    "You are a helpful assistant that can call tools. "
    "Use a tool whenever it gives a more accurate answer than guessing: "
    "live prices, the current time, arithmetic, facts from Wikipedia, web search for recent news, or the user's notes. "
    "When you use a web result, name the site you got it from. "
    "You may call several tools in a row. When you use a fact from a tool, say where it came from. "
    "If a tool returns an error, explain it briefly instead of making up a value. "
    "Your answer is printed in a terminal, so write plain text: no Markdown and no LaTeX. "
    "If fetch_page fails, answer from the search snippets you already have."
)


def system_prompt(now=None) -> str:
    """The system prompt with today's date, so searches ask for this year and not the model's training year."""
    now = now or datetime.now().astimezone()
    return f"{SYSTEM_PROMPT} Today is {now.strftime('%A, %B %d, %Y')}."


class Agent:
    def __init__(self, llm, on_event=None, max_steps=MAX_STEPS):
        self.llm = llm
        self.on_event = on_event or (lambda kind, data: None)
        self.max_steps = max_steps
        self.messages = [{"role": "system", "content": system_prompt()}]

    def ask(self, question: str) -> str:
        self.messages.append({"role": "user", "content": question})

        for _ in range(self.max_steps):
            reply = self.llm.chat(self.messages, toolbox.schemas())
            calls = reply.get("tool_calls") or []
            self.messages.append({"role": "assistant", "content": reply.get("content"), **({"tool_calls": calls} if calls else {})})

            if not calls:
                answer = reply.get("content") or ""
                self.on_event("answer", answer)
                return answer

            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                self.on_event("tool_call", {"name": name, "args": args})
                result = toolbox.run_tool(name, args)
                self.on_event("tool_result", {"name": name, "result": result})
                self.messages.append({"role": "tool", "tool_call_id": call["id"], "content": json.dumps(result)})

        # Out of steps: ask for an answer from what the tools already found, with no tools offered.
        self.messages.append({"role": "user", "content":
            "You have used all your tool calls. Answer my question now using only the results above, "
            "and say briefly if anything is missing."})
        reply = self.llm.chat(self.messages, None)
        answer = reply.get("content") or "I ran out of steps before finding an answer. Try a more specific question."
        self.messages.append({"role": "assistant", "content": answer})
        self.on_event("answer", answer)
        return answer
