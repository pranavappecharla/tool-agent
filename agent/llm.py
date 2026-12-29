"""A small client for any OpenAI-compatible chat completions API.

Works with Google Gemini (free key from aistudio.google.com), Groq, OpenAI,
or a local Ollama server. Pick one with environment variables, see .env.example.
"""

import os

import requests

PROVIDERS = {
    "gemini": ("https://generativelanguage.googleapis.com/v1beta/openai", "gemini-3.8-flash"),
    "groq": ("https://api.groq.com/openai/v1", "llama-3.3-70b-versatile"),
    "openai": ("https://api.openai.com/v1", "gpt-4o-mini"),
    "ollama": ("http://localhost:11434/v1", "llama3.1"),
}


class LLM:
    def __init__(self, provider=None, model=None, api_key=None, base_url=None):
        provider = provider or os.environ.get("LLM_PROVIDER", "gemini")
        default_url, default_model = PROVIDERS.get(provider, PROVIDERS["gemini"])
        self.base_url = (base_url or os.environ.get("LLM_BASE_URL") or default_url).rstrip("/")
        self.model = model or os.environ.get("LLM_MODEL") or default_model
        self.api_key = api_key or os.environ.get("LLM_API_KEY", "")

    def chat(self, messages: list, tools: list) -> dict:
        """Send the conversation and return the model's reply message."""
        r = requests.post(
            f"{self.base_url}/chat/completions",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "messages": messages, "tools": tools, "temperature": 0.2},
            timeout=60,
        )
        if r.status_code != 200:
            raise RuntimeError(f"LLM request failed ({r.status_code}): {r.text[:300]}")
        return r.json()["choices"][0]["message"]
