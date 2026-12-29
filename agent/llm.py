"""A small client for any OpenAI-compatible chat completions API.

Works with Google Gemini (free key from aistudio.google.com), Groq, OpenAI,
or a local Ollama server. Pick one with environment variables, see .env.example.

If the main model is slow or overloaded, the client retries with backoff and
then moves on to fallback models, so one busy model doesn't end the run.
"""

import os
import time

import requests

RETRY_STATUSES = {500, 502, 503, 504}

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-flash-lite-latest"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "ollama": ("http://localhost:11434/v1", "llama3.1"),
}

# Tried in order when the main model keeps failing. "-latest" aliases are kept
# current by Google, so they don't break when a version is retired. The default
# is flash-lite because its free quota is the largest.
DEFAULT_FALLBACKS = {"gemini": ["gemini-flash-latest", "gemini-3.8-flash"]}


class Target:
    """One model at one provider."""

    def __init__(self, base_url, model, api_key):
        self.base_url, self.model, self.api_key = base_url.rstrip("/"), model, api_key


class LLM:
    def __init__(self, provider=None, model=None, api_key=None, base_url=None, fallbacks=None):
        provider = provider or os.environ.get("LLM_PROVIDER", "gemini")
        default_url, default_model = PROVIDERS.get(provider, PROVIDERS["gemini"])
        base_url = base_url or os.environ.get("LLM_BASE_URL") or default_url
        api_key = api_key or os.environ.get("LLM_API_KEY", "")
        main = model or os.environ.get("LLM_MODEL") or default_model
        self.on_retry = None  # optional callback(message) so the CLI can say what it is doing
        self.current = 0  # index of the model that last worked; later calls start there

        if fallbacks is None:
            env = os.environ.get("LLM_FALLBACK_MODELS")
            fallbacks = [m.strip() for m in env.split(",") if m.strip()] if env is not None \
                else DEFAULT_FALLBACKS.get(provider, [])
        self.targets = [Target(base_url, m, api_key) for m in [main, *fallbacks] if m]
        if os.environ.get("GROQ_API_KEY") and provider != "groq":
            url, groq_model = PROVIDERS["groq"]
            self.targets.append(Target(url, groq_model, os.environ["GROQ_API_KEY"]))

    @property
    def model(self):
        return self.targets[self.current].model

    def _say(self, message):
        if self.on_retry:
            self.on_retry(message)

    def chat(self, messages: list, tools: list | None = None) -> dict:
        """Send the conversation and return the model's reply message."""
        timeout = float(os.environ.get("LLM_TIMEOUT", 60))
        retries = int(os.environ.get("LLM_RETRIES", 2))
        problems = []
        # Start with the model that worked last time, so a busy main model is only waited on once per run.
        for i in range(self.current, len(self.targets)):
            target = self.targets[i]
            if problems:
                self._say(f"{problems[-1]}; switching to {target.model}")
            try:
                reply = self._chat_one(target, messages, tools, timeout, retries)
                self.current = i
                return reply
            except _Retryable as e:
                problems.append(str(e))
        raise RuntimeError(f"{problems[-1]}. Every model was busy or slow; try again in a few minutes. "
                           "Tip: add a free GROQ_API_KEY to .env as a backup.")

    def _chat_one(self, target, messages, tools, timeout, retries):
        body = {"model": target.model, "messages": messages, "temperature": 0.2}
        if tools:
            body["tools"] = tools
        problem = ""
        for attempt in range(retries + 1):
            if attempt:
                self._say(f"{problem}; retrying in {2 ** attempt}s ({attempt}/{retries})")
                time.sleep(2 ** attempt)
            try:
                r = requests.post(f"{target.base_url}/chat/completions", json=body, timeout=timeout,
                                  headers={"Authorization": f"Bearer {target.api_key}"})
            except requests.Timeout:
                problem = f"{target.model} did not answer within {timeout:.0f} seconds"
                continue
            except requests.ConnectionError:
                problem = f"could not connect to {target.base_url} (check your internet)"
                continue
            if r.status_code == 429:
                # Quota used up: waiting a few seconds rarely helps, so go straight to the next model.
                raise _Retryable(f"{target.model} hit its rate limit (HTTP 429)")
            if r.status_code in RETRY_STATUSES:
                problem = f"{target.model} is busy (HTTP {r.status_code})"
                continue
            if r.status_code == 404 and target is not self.targets[0]:
                raise _Retryable(f"{target.model} is not available")  # a fallback name that doesn't exist
            if r.status_code != 200:
                raise RuntimeError(f"LLM request failed ({r.status_code}): {r.text[:300]}")
            return r.json()["choices"][0]["message"]
        raise _Retryable(problem)


class _Retryable(Exception):
    pass
