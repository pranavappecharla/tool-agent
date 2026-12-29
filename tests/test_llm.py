import pytest
import requests

from agent import llm


class Resp:
    def __init__(self, status, body=None):
        self.status_code, self._body, self.text = status, body, "busy"

    def json(self):
        return self._body


OK = Resp(200, {"choices": [{"message": {"role": "assistant", "content": "hi"}}]})


@pytest.fixture(autouse=True)
def no_sleep(monkeypatch):
    monkeypatch.setattr(llm.time, "sleep", lambda s: None)


def fake_post(replies):
    def post(*a, **k):
        r = replies.pop(0)
        if isinstance(r, Exception):
            raise r
        return r
    return post


def test_retries_after_timeout_then_succeeds(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", fake_post([requests.Timeout(), Resp(503), OK]))
    assert llm.LLM(api_key="k").chat([], [])["content"] == "hi"


def test_gives_friendly_error_after_all_retries(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", fake_post([requests.Timeout()] * 4))
    with pytest.raises(RuntimeError, match="did not answer within"):
        llm.LLM(api_key="k").chat([], [])


def test_does_not_retry_bad_request(monkeypatch):
    replies = [Resp(400), OK]
    monkeypatch.setattr(llm.requests, "post", fake_post(replies))
    with pytest.raises(RuntimeError, match="400"):
        llm.LLM(api_key="k").chat([], [])
    assert len(replies) == 1
