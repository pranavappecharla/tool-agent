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
    assert llm.LLM(api_key="k", fallbacks=[]).chat([], [])["content"] == "hi"


def test_gives_friendly_error_after_all_retries(monkeypatch):
    monkeypatch.setattr(llm.requests, "post", fake_post([requests.Timeout()] * 3))
    with pytest.raises(RuntimeError, match="did not answer within"):
        llm.LLM(api_key="k", fallbacks=[]).chat([], [])


def test_does_not_retry_bad_request(monkeypatch):
    replies = [Resp(400), OK]
    monkeypatch.setattr(llm.requests, "post", fake_post(replies))
    with pytest.raises(RuntimeError, match="400"):
        llm.LLM(api_key="k", fallbacks=[]).chat([], [])
    assert len(replies) == 1


@pytest.fixture
def no_env(monkeypatch):
    for k in ("GROQ_API_KEY", "LLM_FALLBACK_MODELS", "LLM_MODEL", "LLM_PROVIDER"):
        monkeypatch.delenv(k, raising=False)


def test_switches_to_fallback_model_when_main_is_busy(monkeypatch, no_env):
    sent = []

    def post(url, json, **k):
        sent.append(json["model"])
        return OK if json["model"] == "backup" else Resp(503)

    monkeypatch.setattr(llm.requests, "post", post)
    client = llm.LLM(api_key="k", model="main", fallbacks=["backup"])
    assert client.chat([], [])["content"] == "hi"
    assert sent == ["main", "main", "main", "backup"]


def test_skips_fallback_that_does_not_exist(monkeypatch, no_env):
    def post(url, json, **k):
        return {"main": Resp(503), "gone": Resp(404)}.get(json["model"], OK)

    monkeypatch.setattr(llm.requests, "post", post)
    client = llm.LLM(api_key="k", model="main", fallbacks=["gone", "works"])
    assert client.chat([], [])["content"] == "hi"


def test_groq_key_adds_groq_as_last_backup(monkeypatch, no_env):
    monkeypatch.setenv("GROQ_API_KEY", "g")
    client = llm.LLM(api_key="k")
    assert client.targets[-1].base_url.startswith("https://api.groq.com")
    assert [t.model for t in client.targets][:3] == ["gemini-flash-lite-latest", "gemini-flash-latest", "gemini-3.8-flash"]


def test_no_tools_key_when_tools_empty(monkeypatch, no_env):
    bodies = []
    monkeypatch.setattr(llm.requests, "post", lambda url, json, **k: bodies.append(json) or OK)
    llm.LLM(api_key="k", fallbacks=[]).chat([], None)
    assert "tools" not in bodies[0]


def test_stays_on_fallback_for_the_rest_of_the_run(monkeypatch, no_env):
    sent = []

    def post(url, json, **k):
        sent.append(json["model"])
        return OK if json["model"] == "backup" else Resp(503)

    monkeypatch.setattr(llm.requests, "post", post)
    client = llm.LLM(api_key="k", model="main", fallbacks=["backup"])
    client.chat([], [])
    client.chat([], [])
    assert sent == ["main", "main", "main", "backup", "backup"]
    assert client.model == "backup"


def test_rate_limit_moves_on_without_waiting(monkeypatch, no_env):
    sent = []

    def post(url, json, **k):
        sent.append(json["model"])
        return Resp(429) if json["model"] == "main" else OK

    monkeypatch.setattr(llm.requests, "post", post)
    llm.LLM(api_key="k", model="main", fallbacks=["backup"]).chat([], [])
    assert sent == ["main", "backup"]
