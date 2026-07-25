"""
Local Ollama client -- stdlib urllib only, no `requests` dependency.

Start the server first:  ollama serve
Pull a chat model:       ollama pull llama3.1
The model name and host are config values, not hardcoded.
"""

from __future__ import annotations

import json
import socket
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import List, Optional

from ..config import OLLAMA_HOST, OLLAMA_MODEL, OLLAMA_TEMPERATURE


@dataclass
class OllamaConfig:
    host: str = OLLAMA_HOST
    model: str = OLLAMA_MODEL
    temperature: float = OLLAMA_TEMPERATURE
    format_json: bool = True
    timeout_s: float = 600.0
    keep_alive: str = "10m"
    num_predict: int = 2048


class OllamaError(RuntimeError):
    pass


class OllamaClient:
    def __init__(self, cfg: Optional[OllamaConfig] = None) -> None:
        self.cfg = cfg or OllamaConfig()

    def _post(self, path: str, payload: dict) -> dict:
        url = self.cfg.host.rstrip("/") + path
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=data, method="POST",
                                     headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.cfg.timeout_s) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace") if e.fp else ""
            raise OllamaError(f"Ollama HTTP {e.code} on {path}: {body[:300]}") from e
        except urllib.error.URLError as e:
            raise ConnectionError(
                f"Cannot reach Ollama at {self.cfg.host} ({e.reason}). "
                "Is the server running? Try:  ollama serve") from e
        except (socket.timeout, TimeoutError) as e:
            raise ConnectionError(f"Ollama timed out after {self.cfg.timeout_s}s") from e

    def ping(self) -> bool:
        try:
            with urllib.request.urlopen(self.cfg.host.rstrip("/") + "/api/tags", timeout=5) as r:
                return r.status == 200
        except Exception:
            return False

    def list_models(self) -> List[str]:
        try:
            with urllib.request.urlopen(self.cfg.host.rstrip("/") + "/api/tags", timeout=5) as r:
                data = json.loads(r.read().decode("utf-8"))
        except Exception:
            return []
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    def chat(self, system: str, user: str, model: Optional[str] = None) -> str:
        payload = {
            "model": model or self.cfg.model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "stream": False,
            "keep_alive": self.cfg.keep_alive,
            "options": {"temperature": self.cfg.temperature, "num_predict": self.cfg.num_predict},
        }
        if self.cfg.format_json:
            payload["format"] = "json"
        resp = self._post("/api/chat", payload)
        content = (resp.get("message") or {}).get("content", "").strip()
        if not content:
            raise OllamaError(f"Empty response from Ollama. Full payload: {resp!r}")
        return content
