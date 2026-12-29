"""Tests for the agent loop, using a fake model so no API key or network is needed."""

import json

from agent.loop import Agent


class FakeLLM:
    """Replays a fixed list of replies and records what it was sent."""

    def __init__(self, replies):
        self.replies = list(replies)
        self.calls = []
        self.tools_sent = []

    def chat(self, messages, tools):
        self.calls.append([dict(m) for m in messages])
        self.tools_sent.append(tools)
        return self.replies.pop(0)


def tool_call(call_id, name, args):
    return {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}


def test_plain_answer_needs_no_tools():
    llm = FakeLLM([{"content": "Hi Sai!"}])
    assert Agent(llm).ask("hello") == "Hi Sai!"
    assert len(llm.calls) == 1


def test_runs_a_tool_then_answers():
    llm = FakeLLM([
        {"content": None, "tool_calls": [tool_call("c1", "calculator", {"expression": "15 * 4"})]},
        {"content": "15 times 4 is 60."},
    ])
    events = []
    answer = Agent(llm, on_event=lambda k, d: events.append(k)).ask("what is 15*4?")

    assert answer == "15 times 4 is 60."
    tool_msg = llm.calls[1][-1]
    assert tool_msg["role"] == "tool" and tool_msg["tool_call_id"] == "c1"
    assert json.loads(tool_msg["content"])["result"] == 60
    assert events == ["tool_call", "tool_result", "answer"]


def test_several_tools_in_one_step():
    llm = FakeLLM([
        {"content": None, "tool_calls": [
            tool_call("a", "calculator", {"expression": "1 + 1"}),
            tool_call("b", "calculator", {"expression": "2 + 2"}),
        ]},
        {"content": "2 and 4"},
    ])
    Agent(llm).ask("two sums")
    tool_msgs = [m for m in llm.calls[1] if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_msgs] == ["a", "b"]


def test_stops_after_max_steps():
    looping = {"content": None, "tool_calls": [tool_call("x", "calculator", {"expression": "1"})]}
    llm = FakeLLM([looping] * 3 + [{"content": "Best answer from what I found."}])
    answer = Agent(llm, max_steps=3).ask("loop forever")
    assert answer == "Best answer from what I found."
    assert llm.tools_sent[-1] is None  # the last call offers no tools, so the model must answer


def test_bad_json_arguments_do_not_crash():
    broken = {"id": "z", "type": "function", "function": {"name": "calculator", "arguments": "{not json"}}
    llm = FakeLLM([{"content": None, "tool_calls": [broken]}, {"content": "sorry"}])
    assert Agent(llm).ask("?") == "sorry"
    assert "error" in json.loads(llm.calls[1][-1]["content"])


def test_system_prompt_has_todays_date():
    from datetime import datetime
    from agent.loop import system_prompt
    assert "Today is Tuesday, December 29, 2026." in system_prompt(datetime(2026, 12, 29))
