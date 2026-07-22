"""
Lightweight, Zero-Dependency OpenAI-Compatible HTTP Client for FinVis-Bench.
Supports Groq, Cerebras, OpenRouter, and custom endpoints via pure Python urllib.
"""

import json
import os
import urllib.request
import urllib.error
from pathlib import Path


def load_env():
    root_dir = Path(__file__).resolve().parents[1]
    env_file = root_dir / ".env"
    if env_file.exists():
        with open(env_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line and not line.startswith("#") and "=" in line:
                    k, v = line.split("=", 1)
                    val = v.strip()
                    if val:
                        os.environ.setdefault(k.strip(), val)


load_env()


class ChoiceMessage:
    def __init__(self, content: str):
        self.content = content


class Choice:
    def __init__(self, content: str):
        self.message = ChoiceMessage(content)


class ChatCompletionResponse:
    def __init__(self, content: str):
        self.choices = [Choice(content)]


class OpenAICompatClient:
    def __init__(self, api_key: str = None, base_url: str = "https://api.groq.com/openai/v1", default_headers: dict = None):
        self.api_key = api_key or ""
        self.base_url = base_url.rstrip("/") if base_url else "https://api.groq.com/openai/v1"
        self.default_headers = default_headers or {}

    @property
    def chat(self):
        return self

    @property
    def completions(self):
        return self

    def create(self, model: str, messages: list, temperature: float = 0.0, max_tokens: int = 4096, **kwargs):
        url = f"{self.base_url}/chat/completions"
        clean_key = self.api_key.strip() if self.api_key else ""
        headers = {
            "Content-Type": "application/json",
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
            "Authorization": f"Bearer {clean_key}",
            **self.default_headers
        }
        payload = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens
        }
        if "response_format" in kwargs and kwargs["response_format"].get("type") == "json_object":
            payload["response_format"] = {"type": "json_object"}

        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers=headers, method="POST")

        try:
            with urllib.request.urlopen(req, timeout=90) as response:
                res_body = response.read().decode("utf-8")
                res_json = json.loads(res_body)
                content = res_json["choices"][0]["message"]["content"]
                return ChatCompletionResponse(content)
        except urllib.error.HTTPError as e:
            err_text = e.read().decode("utf-8", errors="ignore")
            raise RuntimeError(f"HTTP {e.code} Error for model {model}: {err_text}")
        except Exception as e:
            raise RuntimeError(f"Connection Error for model {model}: {str(e)}")
