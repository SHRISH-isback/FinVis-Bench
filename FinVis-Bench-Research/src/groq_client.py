"""
Rotating Groq API Client for FinVis-Bench.
Automatically rotates API keys on rate limit / quota events.
"""

import os
import time
from typing import List, Tuple
from src.openai_compat import OpenAICompatClient


class _CompletionsWrapper:
    def __init__(self, parent_client: 'RotatingGroqClient'):
        self.parent_client = parent_client

    def create(self, *args, **kwargs):
        return self.parent_client.execute_with_retry(*args, **kwargs)


class _ChatWrapper:
    def __init__(self, parent_client: 'RotatingGroqClient'):
        self.completions = _CompletionsWrapper(parent_client)


class RotatingGroqClient:
    def __init__(self):
        """Initializes a Groq client that automatically rotates between available API keys on rate limits."""
        self.keys: List[Tuple[str, str]] = []
        for key_name in ["GROQ_API_KEY", "GROQ_API_KEY_2", "GROQ_API_KEY_3"]:
            val = os.getenv(key_name)
            if val:
                self.keys.append((key_name, val))

        self.current_idx = 0
        self.client: OpenAI = None
        self.current_key_name: str = None
        self._chat = _ChatWrapper(self)
        self._init_current_client()

    def _init_current_client(self):
        if self.keys:
            name, key = self.keys[self.current_idx]
            self.client = OpenAICompatClient(
                api_key=key,
                base_url="https://api.groq.com/openai/v1"
            )
            self.current_key_name = name
        else:
            # Fallback to standard env lookup
            self.client = OpenAICompatClient(
                api_key=os.getenv("GROQ_API_KEY"),
                base_url="https://api.groq.com/openai/v1"
            )
            self.current_key_name = "GROQ_API_KEY"

    def rotate_key(self) -> bool:
        if len(self.keys) <= 1:
            return False
        self.current_idx = (self.current_idx + 1) % len(self.keys)
        self._init_current_client()
        print(f"\n[RotatingGroqClient] Limit/Quota hit. Rotated to: {self.current_key_name}")
        return True

    def execute_with_retry(self, *args, **kwargs):
        max_attempts = max(len(self.keys), 1) + 2
        for attempt in range(max_attempts):
            try:
                return self.client.chat.completions.create(*args, **kwargs)
            except Exception as e:
                is_quota_issue = (
                    "429" in str(e) or "413" in str(e)
                    or "rate_limit_exceeded" in str(e).lower()
                    or "too large" in str(e).lower()
                    or "quota" in str(e).lower()
                )

                if is_quota_issue and attempt < max_attempts - 1:
                    if len(self.keys) > 1 and attempt < len(self.keys) - 1:
                        if self.rotate_key():
                            continue
                    sleep_time = 2.0
                    print(f"\n[RotatingGroqClient] Rate limit hit. Sleeping {sleep_time}s before retry...")
                    time.sleep(sleep_time)
                    continue
                raise e

    @property
    def chat(self) -> _ChatWrapper:
        return self._chat
