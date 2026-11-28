"""The one place that talks to OpenRouter. Used by the labeler and by the message drafter.

Needs in .env:  OPENROUTER_API_KEY=...   and (optional)  PREDICTOR_MODEL=<model id>
Use the same model id that worked in your first OpenRouter call.
"""
import json
import os
import re
from typing import Any, Dict, Optional

import requests

API_URL = "https://openrouter.ai/api/v1/chat/completions"


def parse_json(text: str) -> Any:
    """Parse the model's answer even if it wrapped the JSON in markdown fences or chatter."""
    text = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if m:
            return json.loads(m.group(0))
        raise


class OpenRouterClient:
    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None, timeout: int = 60):
        self.api_key = api_key or os.environ.get("OPENROUTER_API_KEY")
        self.model = model or os.environ.get("PREDICTOR_MODEL", "openai/gpt-4o-mini")
        self.timeout = timeout
        if not self.api_key:
            raise RuntimeError("OPENROUTER_API_KEY is not set (put it in .env)")

    def complete_json(self, system: str, user: str) -> Any:
        """One chat call (temperature 0) whose answer must be JSON."""
        resp = requests.post(
            API_URL,
            headers={"Authorization": f"Bearer {self.api_key}", "Content-Type": "application/json"},
            json={"model": self.model, "temperature": 0,
                  "messages": [{"role": "system", "content": system},
                               {"role": "user", "content": user}]},
            timeout=self.timeout)
        if resp.status_code >= 400:             # 401 = bad key, 404 = bad model id, 429 = rate limit
            raise RuntimeError(f"OpenRouter returned HTTP {resp.status_code}: {resp.text[:300]}")
        return parse_json(resp.json()["choices"][0]["message"]["content"])