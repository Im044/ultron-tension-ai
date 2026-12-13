"""Hybrid Brain router & free cloud provider manager for Ultron.

Supports multiple free OpenAI-compatible cloud providers (Groq, Gemini,
Cerebras, OpenRouter, NVIDIA NIM, Mistral, custom endpoints, OmniRoute),
optional zero-key fallback (Pollinations) for non-private queries, and
local Ollama (/api/chat with tool calling and think=False).
"""

from __future__ import annotations

import json
import logging
import os
import re
import socket
import sqlite3
import threading
import time
from collections.abc import Generator
from pathlib import Path
from typing import Any

import httpx

from ultron.core.paths import get_config_dir

logger = logging.getLogger(__name__)

VALID_MODES = ("hybrid", "cloud_first", "local_only")
COOLDOWN_SECONDS = 60.0

PROVIDERS: dict[str, dict[str, Any]] = {
    "omniroute": {
        "id": "omniroute",
        "name": "OmniRoute",
        "env_var": "OMNIROUTE_API_KEY",
        "alt_env_vars": (),
        "endpoint": "http://127.0.0.1:20128/v1/chat/completions",
        "model": "ultron-free",
        "free_signup_url": "http://127.0.0.1:20128",
        "requires_key": False,
    },
    "groq": {
        "id": "groq",
        "name": "Groq",
        "env_var": "GROQ_API_KEY",
        "alt_env_vars": (),
        "endpoint": "https://api.groq.com/openai/v1/chat/completions",
        "model": "llama-3.3-70b-versatile",
        "free_signup_url": "https://console.groq.com/keys",
        "requires_key": True,
    },
    "gemini": {
        "id": "gemini",
        "name": "Google Gemini",
        "env_var": "GEMINI_API_KEY",
        "alt_env_vars": ("GOOGLE_API_KEY",),
        "endpoint": (
            "https://generativelanguage.googleapis.com/v1beta/openai/chat/completions"
        ),
        "model": "gemini-2.5-flash",
        "free_signup_url": "https://aistudio.google.com/apikey",
        "requires_key": True,
    },
    "cerebras": {
        "id": "cerebras",
        "name": "Cerebras",
        "env_var": "CEREBRAS_API_KEY",
        "alt_env_vars": (),
        "endpoint": "https://api.cerebras.ai/v1/chat/completions",
        "model": "llama-3.3-70b",
        "free_signup_url": "https://cloud.cerebras.ai/",
        "requires_key": True,
    },
    "openrouter": {
        "id": "openrouter",
        "name": "OpenRouter",
        "env_var": "OPENROUTER_API_KEY",
        "alt_env_vars": (),
        "endpoint": "https://openrouter.ai/api/v1/chat/completions",
        "model": "openrouter/free",
        "free_signup_url": "https://openrouter.ai/keys",
        "requires_key": True,
    },
    "nvidia": {
        "id": "nvidia",
        "name": "NVIDIA NIM",
        "env_var": "NVIDIA_API_KEY",
        "alt_env_vars": (),
        "endpoint": "https://integrate.api.nvidia.com/v1/chat/completions",
        "model": "meta/llama-3.3-70b-instruct",
        "free_signup_url": "https://build.nvidia.com/",
        "requires_key": True,
    },
    "mistral": {
        "id": "mistral",
        "name": "Mistral",
        "env_var": "MISTRAL_API_KEY",
        "alt_env_vars": (),
        "endpoint": "https://api.mistral.ai/v1/chat/completions",
        "model": "mistral-small-latest",
        "free_signup_url": "https://console.mistral.ai/api-keys",
        "requires_key": True,
    },
    "custom": {
        "id": "custom",
        "name": "Custom OpenAI-Compatible",
        "env_var": "ULTRON_CUSTOM_API_KEY",
        "alt_env_vars": (),
        "endpoint": "",
        "model": "",
        "free_signup_url": "",
        "requires_key": False,
    },
    "pollinations": {
        "id": "pollinations",
        "name": "Pollinations (Zero-Key)",
        "env_var": None,
        "alt_env_vars": (),
        "endpoint": "https://text.pollinations.ai/openai",
        "model": "openai",
        "free_signup_url": "https://text.pollinations.ai/",
        "requires_key": False,
    },
}

_PROVIDER_KEY_ENV: dict[str, str] = {
    pid: spec["env_var"] for pid, spec in PROVIDERS.items() if spec.get("env_var")
}

_COOLDOWN: dict[str, float] = {}
_LAST_LATENCY_MS: dict[str, int] = {}
_LAST_ERROR: dict[str, str] = {}
_LAST_SERVED: dict[str, Any] | None = None
_LOCK = threading.Lock()

_PRIVATE_RE = re.compile(
    r"\b("
    r"e-?mails?|gmail|inbox|draft\s+mail|send\s+(?:an?\s+)?email"
    r"|calendar|meetings?|appointments?|schedule"
    r"|files?|folders?|directory|documents?|downloads?|desktop"
    r"|screen(?:shot)?|clipboard|on\s+my\s+screen"
    r"|passwords?|passcodes?|secrets?|api[_ ]?keys?|tokens?|credentials?|otp"
    r"|remind(?:ers?)?|remember|forget|recall|memory"
    r"|bug\s*bounty|pentest|recon"
    r"|scan\s+(?:my|the)\s+(?:laptop|pc|computer|system)"
    r"|app\s+usage|startup\s+apps?|temp\s+files?"
    r"|my\s+(?:pc|laptop|computer|system|machine|battery|disk|ram|cpu)"
    r"|lock\s+(?:my|the)\s+(?:pc|laptop|computer|screen)"
    r"|morning\s+brief"
    r")\b",
    re.I,
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?(?:</think>|$)", re.S | re.I)


def is_private_query(text: str) -> bool:
    """Return True if *text* looks like a personal, local, or PC-private query."""
    if not text:
        return False
    return bool(_PRIVATE_RE.search(text))


def _messages_look_private(messages: list[dict[str, Any]]) -> bool:
    for msg in reversed(messages):
        if msg.get("role") == "user":
            content = msg.get("content")
            if isinstance(content, str):
                return is_private_query(content)
            return False
    return False


def _config_path() -> Path:
    return get_config_dir() / "ultron-hybrid.json"


def _keys_env_path() -> Path:
    return get_config_dir() / "cloud-keys.env"


def _ollama_host() -> str:
    return os.environ.get("OLLAMA_HOST", "http://127.0.0.1:11434").rstrip("/")


def _omniroute_base() -> str:
    return os.environ.get("OMNIROUTE_URL", "http://127.0.0.1:20128").rstrip("/")


def _default_config() -> dict[str, Any]:
    return {
        "mode": "hybrid",
        "local_model": os.environ.get("OMNIROUTE_LOCAL_FALLBACK", "qwen3.5:2b"),
        "privacy_local": True,
        "zero_key_cloud": True,
        "custom_base_url": "",
        "custom_model": "",
    }


def load_hybrid_config() -> dict[str, Any]:
    """Load routing preferences from ultron-hybrid.json with defaults."""
    cfg = _default_config()
    path = _config_path()
    if path.exists():
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                mode = str(raw.get("mode", cfg["mode"])).strip()
                if mode in VALID_MODES:
                    cfg["mode"] = mode
                if raw.get("local_model"):
                    cfg["local_model"] = str(raw["local_model"]).strip()
                if "privacy_local" in raw:
                    cfg["privacy_local"] = bool(raw["privacy_local"])
                if "zero_key_cloud" in raw:
                    cfg["zero_key_cloud"] = bool(raw["zero_key_cloud"])
                if "custom_base_url" in raw:
                    cfg["custom_base_url"] = str(raw["custom_base_url"] or "").strip()
                if "custom_model" in raw:
                    cfg["custom_model"] = str(raw["custom_model"] or "").strip()
        except (OSError, ValueError, TypeError):
            logger.warning("Failed to read %s; using defaults", path)
    return cfg


def _save_hybrid_config(cfg: dict[str, Any]) -> None:
    path = _config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")


def _read_env_file() -> dict[str, str]:
    vals: dict[str, str] = {}
    env_path = _keys_env_path()
    if not env_path.exists():
        return vals
    try:
        for raw in env_path.read_text(encoding="utf-8-sig").splitlines():
            line = raw.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                val = v.strip()
                if len(val) >= 2 and (
                    (val.startswith('"') and val.endswith('"'))
                    or (val.startswith("'") and val.endswith("'"))
                ):
                    val = val[1:-1]
                vals[k.strip()] = val
    except OSError:
        pass
    return vals


def _resolve_api_key(provider_id: str) -> str:
    spec = PROVIDERS.get(provider_id)
    if not spec:
        return ""
    names: list[str] = []
    if spec.get("env_var"):
        names.append(spec["env_var"])
    names.extend(spec.get("alt_env_vars") or ())
    if not names:
        return ""
    file_vals = _read_env_file()
    for name in names:
        val = os.environ.get(name, "").strip()
        if val:
            return val
    for name in names:
        val = file_vals.get(name, "").strip()
        if val:
            return val
    return ""


def _update_env_file(updates: dict[str, str]) -> None:
    """Update cloud-keys.env in place, preserving all unrelated lines."""
    env_path = _keys_env_path()
    env_path.parent.mkdir(parents=True, exist_ok=True)
    existing: list[str] = []
    if env_path.exists():
        existing = env_path.read_text(encoding="utf-8-sig").splitlines()

    remaining = dict(updates)
    out_lines: list[str] = []
    for raw in existing:
        stripped = raw.strip()
        if stripped and not stripped.startswith("#") and "=" in stripped:
            key = stripped.split("=", 1)[0].strip()
            if key in remaining:
                val = remaining.pop(key)
                if val:
                    out_lines.append(f"{key}={val}")
                continue
        out_lines.append(raw)

    for key, val in remaining.items():
        if val:
            out_lines.append(f"{key}={val}")

    text = "\n".join(out_lines)
    if out_lines:
        text += "\n"
    env_path.write_text(text, encoding="utf-8")


def _tcp_open(host: str, port: int, timeout: float = 0.25) -> bool:
    try:
        socket.create_connection((host, port), timeout).close()
        return True
    except OSError:
        return False


def _omniroute_sqlite_paths() -> list[Path]:
    paths: list[Path] = []
    appdata = os.environ.get("APPDATA", "").strip()
    if appdata:
        paths.append(Path(appdata) / "omniroute" / "storage.sqlite")
    paths.append(Path.home() / ".omniroute" / "storage.sqlite")
    return paths


def _is_nonlocal_provider_name(name: str) -> bool:
    low = name.strip().lower()
    return bool(low) and low not in ("ollama", "ollama-local", "local")


def omniroute_has_cloud() -> bool:
    """Return True if OmniRoute has active non-local cloud providers."""
    for db_path in _omniroute_sqlite_paths():
        if not db_path.is_file():
            continue
        try:
            conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True, timeout=0.5)
            try:
                rows = conn.execute(
                    "SELECT provider FROM provider_connections WHERE is_active = 1"
                ).fetchall()
            finally:
                conn.close()
            if any(_is_nonlocal_provider_name(str(r[0])) for r in rows if r):
                return True
        except sqlite3.Error:
            pass

    base = _omniroute_base()
    try:
        from urllib.parse import urlparse

        parsed = urlparse(base)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or (443 if parsed.scheme == "https" else 80)
        if not _tcp_open(host, port, 0.25):
            return False
        resp = httpx.get(f"{base}/api/v1/providers", timeout=0.8)
        if resp.status_code != 200:
            return False
        data = resp.json()
        items = (
            data
            if isinstance(data, list)
            else data.get("providers") or data.get("connections") or []
        )
        for item in items:
            if not isinstance(item, dict):
                continue
            active = item.get(
                "is_active", item.get("active", item.get("enabled", True))
            )
            name = str(item.get("provider") or item.get("id") or item.get("name") or "")
            if active and _is_nonlocal_provider_name(name):
                return True
    except (httpx.HTTPError, ValueError, TypeError, OSError):
        pass
    return False


def _normalize_custom_endpoint(base_url: str) -> str:
    url = base_url.strip().rstrip("/")
    if not url:
        return ""
    if url.endswith("/chat/completions"):
        return url
    if url.endswith("/v1") or url.endswith("/openai"):
        return f"{url}/chat/completions"
    return f"{url}/v1/chat/completions"


def _provider_endpoint_and_model(
    provider_id: str, cfg: dict[str, Any]
) -> tuple[str, str]:
    if provider_id == "omniroute":
        return f"{_omniroute_base()}/v1/chat/completions", PROVIDERS["omniroute"][
            "model"
        ]
    if provider_id == "custom":
        return (
            _normalize_custom_endpoint(cfg.get("custom_base_url", "")),
            cfg.get("custom_model", "") or "gpt-4o-mini",
        )
    spec = PROVIDERS[provider_id]
    return spec["endpoint"], spec["model"]


def _is_provider_configured(provider_id: str, cfg: dict[str, Any]) -> bool:
    if provider_id == "omniroute":
        return omniroute_has_cloud()
    if provider_id == "pollinations":
        return bool(cfg.get("zero_key_cloud", True))
    if provider_id == "custom":
        return bool(cfg.get("custom_base_url", "").strip())
    return bool(_resolve_api_key(provider_id))


def _in_cooldown(provider_id: str) -> float:
    with _LOCK:
        expiry = _COOLDOWN.get(provider_id, 0.0)
    rem = expiry - time.monotonic()
    return rem if rem > 0 else 0.0


def _mark_failure(provider_id: str, err: str) -> None:
    with _LOCK:
        _COOLDOWN[provider_id] = time.monotonic() + COOLDOWN_SECONDS
        _LAST_ERROR[provider_id] = err[:200]


def _mark_success(provider_id: str, model: str, latency_ms: int) -> None:
    global _LAST_SERVED
    label = f"{provider_id}:{model}"
    with _LOCK:
        _COOLDOWN.pop(provider_id, None)
        _LAST_ERROR.pop(provider_id, None)
        _LAST_LATENCY_MS[provider_id] = latency_ms
        _LAST_SERVED = {
            "provider": provider_id,
            "model": model,
            "label": label,
            "latency_ms": latency_ms,
            "at": time.time(),
        }


def last_status() -> dict[str, Any] | None:
    """Return metadata for the most recent successful completion."""
    with _LOCK:
        return dict(_LAST_SERVED) if _LAST_SERVED else None


def _strip_think(text: str) -> str:
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text).strip()


class _ThinkFilter:
    """Stateful streaming filter that removes <think>...</think> blocks."""

    def __init__(self) -> None:
        self._buf = ""
        self._in_think = False

    def feed(self, chunk: str) -> str:
        if not chunk:
            return ""
        self._buf += chunk
        out: list[str] = []
        while self._buf:
            if self._in_think:
                end = self._buf.lower().find("</think>")
                if end == -1:
                    if len(self._buf) > 8:
                        self._buf = self._buf[-8:]
                    break
                self._buf = self._buf[end + 8 :]
                self._in_think = False
            else:
                low = self._buf.lower()
                start = low.find("<think>")
                if start != -1:
                    if start > 0:
                        out.append(self._buf[:start])
                    self._buf = self._buf[start + 7 :]
                    self._in_think = True
                else:
                    # Hold a short tail if it could be a partial "<think>" tag.
                    hold = 0
                    lt = self._buf.rfind("<")
                    if lt != -1 and "<think>".startswith(self._buf[lt:].lower()):
                        hold = len(self._buf) - lt
                    if hold:
                        if lt > 0:
                            out.append(self._buf[:lt])
                        self._buf = self._buf[lt:]
                    else:
                        out.append(self._buf)
                        self._buf = ""
                    break
        return "".join(out)

    def flush(self) -> str:
        if self._in_think:
            self._buf = ""
            return ""
        rem = self._buf
        self._buf = ""
        return rem


def _build_candidates(cfg: dict[str, Any], *, is_private: bool) -> list[str]:
    mode = cfg.get("mode", "hybrid")
    if mode == "local_only":
        return ["ollama"]

    candidates: list[str] = []
    # User's keyed cloud providers first, then OmniRoute, then zero-key/local.
    keyed_order = (
        "groq",
        "gemini",
        "cerebras",
        "openrouter",
        "nvidia",
        "mistral",
        "custom",
        "omniroute",
    )
    for pid in keyed_order:
        if _is_provider_configured(pid, cfg):
            candidates.append(pid)

    if cfg.get("zero_key_cloud", True) and not is_private:
        candidates.append("pollinations")

    candidates.append("ollama")
    return candidates


def _to_ollama_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        entry: dict[str, Any] = {
            "role": role,
            "content": msg.get("content") or "",
        }
        if role == "assistant" and msg.get("tool_calls"):
            converted_calls = []
            for tc in msg["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args or "{}")
                    except ValueError:
                        parsed_args = {}
                elif isinstance(raw_args, dict):
                    parsed_args = raw_args
                else:
                    parsed_args = {}
                converted_calls.append(
                    {
                        "function": {
                            "name": fn.get("name", ""),
                            "arguments": parsed_args,
                        }
                    }
                )
            entry["tool_calls"] = converted_calls
        out.append(entry)
    return out


def _normalize_ollama_tool_calls(
    raw_calls: list[dict[str, Any]] | None,
) -> list[dict[str, Any]] | None:
    if not raw_calls:
        return None
    normalized: list[dict[str, Any]] = []
    for idx, tc in enumerate(raw_calls):
        fn = tc.get("function") or {}
        raw_args = fn.get("arguments", {})
        if isinstance(raw_args, dict):
            args_str = json.dumps(raw_args)
        elif raw_args is None:
            args_str = "{}"
        else:
            args_str = str(raw_args)
        normalized.append(
            {
                "id": tc.get("id") or f"ollama-call-{idx}",
                "type": "function",
                "function": {
                    "name": fn.get("name", ""),
                    "arguments": args_str,
                },
            }
        )
    return normalized or None


def _ollama_complete(
    messages: list[dict[str, Any]],
    cfg: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    timeout: float = 60.0,
) -> tuple[dict[str, Any], str]:
    model = cfg.get("local_model", "qwen3.5:2b")
    body: dict[str, Any] = {
        "model": model,
        "messages": _to_ollama_messages(messages),
        "stream": False,
        "think": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 8192, "num_predict": max_tokens},
    }
    if tools:
        body["tools"] = tools

    t0 = time.monotonic()
    resp = httpx.post(f"{_ollama_host()}/api/chat", json=body, timeout=timeout)
    resp.raise_for_status()
    data = resp.json()
    latency_ms = round((time.monotonic() - t0) * 1000)

    msg = data.get("message") or {}
    clean_content = _strip_think(msg.get("content") or "")
    tool_calls = _normalize_ollama_tool_calls(msg.get("tool_calls"))
    _mark_success("ollama", model, latency_ms)
    return (
        {
            "role": "assistant",
            "content": clean_content,
            "tool_calls": tool_calls,
        },
        f"ollama:{model}",
    )


def _ollama_stream(
    messages: list[dict[str, Any]],
    cfg: dict[str, Any],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    timeout: float = 60.0,
) -> Generator[tuple[str, str], None, tuple[dict[str, Any], str]]:
    model = cfg.get("local_model", "qwen3.5:2b")
    label = f"ollama:{model}"
    body: dict[str, Any] = {
        "model": model,
        "messages": _to_ollama_messages(messages),
        "stream": True,
        "think": False,
        "keep_alive": "10m",
        "options": {"num_ctx": 8192, "num_predict": max_tokens},
    }
    if tools:
        body["tools"] = tools

    t0 = time.monotonic()
    filt = _ThinkFilter()
    content_parts: list[str] = []
    raw_calls: list[dict[str, Any]] = []

    with httpx.stream(
        "POST", f"{_ollama_host()}/api/chat", json=body, timeout=timeout
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.strip():
                continue
            chunk = json.loads(line)
            msg = chunk.get("message") or {}
            delta_raw = msg.get("content") or ""
            if delta_raw:
                clean_delta = filt.feed(delta_raw)
                if clean_delta:
                    content_parts.append(clean_delta)
                    yield clean_delta, label
            if msg.get("tool_calls"):
                raw_calls.extend(msg["tool_calls"])

    tail = filt.flush()
    if tail:
        content_parts.append(tail)
        yield tail, label

    latency_ms = round((time.monotonic() - t0) * 1000)
    _mark_success("ollama", model, latency_ms)
    return (
        {
            "role": "assistant",
            "content": "".join(content_parts),
            "tool_calls": _normalize_ollama_tool_calls(raw_calls),
        },
        label,
    )


def _openai_headers(provider_id: str) -> dict[str, str]:
    headers = {"Content-Type": "application/json"}
    key = _resolve_api_key(provider_id)
    if key:
        headers["Authorization"] = f"Bearer {key}"
    if provider_id == "openrouter":
        headers["HTTP-Referer"] = "https://github.com/openjarvis"
        headers["X-Title"] = "Ultron"
    return headers


def _openai_body(
    provider_id: str,
    model: str,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    *,
    stream: bool,
) -> dict[str, Any]:
    body: dict[str, Any] = {
        "model": model,
        "messages": messages,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if provider_id == "omniroute":
        body["reasoning_effort"] = "none"
    if tools:
        body["tools"] = tools
    return body


def _openai_complete(
    provider_id: str,
    cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    timeout: float = 30.0,
) -> tuple[dict[str, Any], str]:
    endpoint, model = _provider_endpoint_and_model(provider_id, cfg)
    if not endpoint:
        raise ValueError(f"Provider {provider_id} has no endpoint configured")
    body = _openai_body(provider_id, model, messages, tools, max_tokens, stream=False)
    t0 = time.monotonic()
    resp = httpx.post(
        endpoint,
        json=body,
        headers=_openai_headers(provider_id),
        timeout=timeout,
    )
    resp.raise_for_status()
    data = resp.json()
    latency_ms = round((time.monotonic() - t0) * 1000)

    choice = (data.get("choices") or [{}])[0]
    msg = choice.get("message") or {}
    clean_content = _strip_think(msg.get("content") or "")
    out_msg: dict[str, Any] = {
        "role": msg.get("role") or "assistant",
        "content": clean_content,
        "tool_calls": msg.get("tool_calls") or None,
    }
    _mark_success(provider_id, model, latency_ms)
    return out_msg, f"{provider_id}:{model}"


def _openai_stream(
    provider_id: str,
    cfg: dict[str, Any],
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    max_tokens: int,
    timeout: float = 30.0,
) -> Generator[tuple[str, str], None, tuple[dict[str, Any], str]]:
    endpoint, model = _provider_endpoint_and_model(provider_id, cfg)
    if not endpoint:
        raise ValueError(f"Provider {provider_id} has no endpoint configured")
    label = f"{provider_id}:{model}"
    body = _openai_body(provider_id, model, messages, tools, max_tokens, stream=True)
    t0 = time.monotonic()
    filt = _ThinkFilter()
    content_parts: list[str] = []
    calls: dict[int, dict[str, Any]] = {}

    with httpx.stream(
        "POST",
        endpoint,
        json=body,
        headers=_openai_headers(provider_id),
        timeout=timeout,
    ) as resp:
        resp.raise_for_status()
        for line in resp.iter_lines():
            if not line.startswith("data:"):
                continue
            payload = line[5:].strip()
            if payload == "[DONE]":
                break
            try:
                chunk = json.loads(payload)
            except ValueError:
                continue
            choice = (chunk.get("choices") or [{}])[0]
            delta = choice.get("delta") or choice.get("message") or {}
            delta_raw = delta.get("content") or ""
            if delta_raw:
                clean_delta = filt.feed(delta_raw)
                if clean_delta:
                    content_parts.append(clean_delta)
                    yield clean_delta, label
            for tc in delta.get("tool_calls") or []:
                idx = int(tc.get("index", len(calls)))
                slot = calls.setdefault(
                    idx,
                    {
                        "id": "",
                        "type": "function",
                        "function": {"name": "", "arguments": ""},
                    },
                )
                fn = tc.get("function") or {}
                slot["id"] = tc.get("id") or slot["id"]
                slot["function"]["name"] = (
                    slot["function"]["name"] or fn.get("name") or ""
                )
                slot["function"]["arguments"] += fn.get("arguments") or ""

    tail = filt.flush()
    if tail:
        content_parts.append(tail)
        yield tail, label

    latency_ms = round((time.monotonic() - t0) * 1000)
    _mark_success(provider_id, model, latency_ms)
    return (
        {
            "role": "assistant",
            "content": "".join(content_parts),
            "tool_calls": [calls[k] for k in sorted(calls)] or None,
        },
        label,
    )


def _safe_error(exc: Exception) -> str:
    msg = str(exc) or type(exc).__name__
    for env_var in _PROVIDER_KEY_ENV.values():
        secret = os.environ.get(env_var, "").strip()
        if secret and len(secret) >= 6:
            msg = msg.replace(secret, "[hidden]")
    return msg[:200]


def chat_complete(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    is_private: bool = False,
    max_tokens: int = 700,
) -> tuple[dict[str, Any], str]:
    """Run a non-streamed completion across the hybrid candidate chain."""
    cfg = load_hybrid_config()
    effective_private = is_private or (
        bool(cfg.get("privacy_local", True)) and _messages_look_private(messages)
    )
    candidates = _build_candidates(cfg, is_private=effective_private)
    errors: list[str] = []

    for pid in candidates:
        if pid != "ollama" and _in_cooldown(pid) > 0:
            continue
        try:
            if pid == "ollama":
                return _ollama_complete(messages, cfg, tools, max_tokens)
            return _openai_complete(pid, cfg, messages, tools, max_tokens)
        except Exception as exc:
            err = _safe_error(exc)
            logger.warning("Hybrid provider %s failed: %s", pid, err)
            _mark_failure(pid, err)
            errors.append(f"{pid}: {err}")

    raise RuntimeError(
        "All hybrid brain providers failed: " + "; ".join(errors or ["none"])
    )


def chat_stream(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None = None,
    *,
    is_private: bool = False,
    max_tokens: int = 700,
) -> Generator[tuple[str, str], None, tuple[dict[str, Any], str]]:
    """Stream completion deltas as (delta_text, provider_label).

    Returns (full_message_dict, provider_label) on StopIteration.
    """
    cfg = load_hybrid_config()
    effective_private = is_private or (
        bool(cfg.get("privacy_local", True)) and _messages_look_private(messages)
    )
    candidates = _build_candidates(cfg, is_private=effective_private)
    errors: list[str] = []

    for pid in candidates:
        if pid != "ollama" and _in_cooldown(pid) > 0:
            continue
        emitted = False
        try:
            gen = (
                _ollama_stream(messages, cfg, tools, max_tokens)
                if pid == "ollama"
                else _openai_stream(pid, cfg, messages, tools, max_tokens)
            )
            while True:
                try:
                    delta, label = next(gen)
                    emitted = True
                    yield delta, label
                except StopIteration as stop:
                    return stop.value
        except Exception as exc:
            if emitted:
                raise
            err = _safe_error(exc)
            logger.warning("Hybrid stream provider %s failed: %s", pid, err)
            _mark_failure(pid, err)
            errors.append(f"{pid}: {err}")

    raise RuntimeError(
        "All hybrid brain providers failed: " + "; ".join(errors or ["none"])
    )


def _list_ollama_models() -> list[str]:
    try:
        resp = httpx.get(f"{_ollama_host()}/api/tags", timeout=1.5)
        if resp.status_code != 200:
            return []
        data = resp.json()
        return [
            str(m["name"])
            for m in data.get("models", [])
            if isinstance(m, dict) and m.get("name")
        ]
    except (httpx.HTTPError, ValueError, TypeError):
        return []


def get_hybrid_status() -> dict[str, Any]:
    """Return current routing config, provider readiness (no secrets), and telemetry."""
    cfg = load_hybrid_config()
    providers_out: list[dict[str, Any]] = []
    for pid, spec in PROVIDERS.items():
        configured = _is_provider_configured(pid, cfg)
        _, model = _provider_endpoint_and_model(pid, cfg)
        cooldown_s = round(_in_cooldown(pid), 1)
        with _LOCK:
            last_latency = _LAST_LATENCY_MS.get(pid)
        providers_out.append(
            {
                "id": pid,
                "name": spec["name"],
                "configured": configured,
                "free_signup_url": spec["free_signup_url"],
                "model": model,
                "healthy": configured and cooldown_s == 0,
                "last_latency_ms": last_latency,
                "cooldown_s": cooldown_s,
            }
        )

    return {
        "mode": cfg["mode"],
        "local_model": cfg["local_model"],
        "privacy_local": cfg["privacy_local"],
        "zero_key_cloud": cfg["zero_key_cloud"],
        "custom_base_url": cfg["custom_base_url"],
        "custom_model": cfg["custom_model"],
        "ollama_models": _list_ollama_models(),
        "providers": providers_out,
        "last_served": last_status(),
    }


def _sync_omniroute_best_effort(api_keys: dict[str, str]) -> None:
    """Best-effort async sync of updated keys to OmniRoute on 127.0.0.1:20128."""
    base = _omniroute_base()

    def _worker() -> None:
        if not _tcp_open("127.0.0.1", 20128, 0.25):
            return
        for pid, key in api_keys.items():
            if not key or pid not in PROVIDERS:
                continue
            try:
                httpx.post(
                    f"{base}/api/v1/providers",
                    json={"provider": pid, "apiKey": key},
                    timeout=1.5,
                )
            except httpx.HTTPError:
                pass

    t = threading.Thread(target=_worker, daemon=True)
    t.start()


def update_hybrid_config(payload: dict[str, Any]) -> dict[str, Any]:
    """Update ultron-hybrid.json and optionally cloud-keys.env, returning status."""
    cfg = load_hybrid_config()

    if "mode" in payload and payload["mode"] is not None:
        mode = str(payload["mode"]).strip()
        if mode not in VALID_MODES:
            raise ValueError(f"Invalid mode {mode!r}; expected one of {VALID_MODES}")
        cfg["mode"] = mode

    if "local_model" in payload and payload["local_model"] is not None:
        local_model = str(payload["local_model"]).strip()
        if local_model:
            cfg["local_model"] = local_model

    if "privacy_local" in payload and payload["privacy_local"] is not None:
        cfg["privacy_local"] = bool(payload["privacy_local"])

    if "zero_key_cloud" in payload and payload["zero_key_cloud"] is not None:
        cfg["zero_key_cloud"] = bool(payload["zero_key_cloud"])

    if "custom_base_url" in payload and payload["custom_base_url"] is not None:
        cfg["custom_base_url"] = str(payload["custom_base_url"]).strip()

    if "custom_model" in payload and payload["custom_model"] is not None:
        cfg["custom_model"] = str(payload["custom_model"]).strip()

    _save_hybrid_config(cfg)

    raw_keys = payload.get("api_keys")
    if isinstance(raw_keys, dict):
        env_updates: dict[str, str] = {}
        sync_keys: dict[str, str] = {}
        for raw_pid, raw_val in raw_keys.items():
            pid = str(raw_pid).strip().lower()
            val = str(raw_val or "").strip()
            env_name = _PROVIDER_KEY_ENV.get(pid)
            if not env_name and str(raw_pid).endswith("_API_KEY"):
                env_name = str(raw_pid).strip()
            if not env_name:
                continue
            env_updates[env_name] = val
            if val:
                os.environ[env_name] = val
                sync_keys[pid] = val
            else:
                os.environ.pop(env_name, None)
                for alt in PROVIDERS.get(pid, {}).get("alt_env_vars", ()):
                    env_updates[alt] = ""
                    os.environ.pop(alt, None)
            with _LOCK:
                _COOLDOWN.pop(pid, None)
        if env_updates:
            _update_env_file(env_updates)
        if sync_keys:
            _sync_omniroute_best_effort(sync_keys)

    return get_hybrid_status()


def test_provider(provider_id: str) -> dict[str, Any]:
    """Run a quick 'Reply OK' health probe against *provider_id* (15s timeout)."""
    pid = provider_id.strip().lower()
    cfg = load_hybrid_config()

    if pid != "ollama" and pid not in PROVIDERS:
        return {
            "ok": False,
            "provider": pid,
            "model": "",
            "latency_ms": None,
            "error": f"Unknown provider: {pid}",
        }

    if pid == "ollama":
        model = cfg.get("local_model", "qwen3.5:2b")
        t0 = time.monotonic()
        try:
            _ollama_complete(
                [{"role": "user", "content": "Reply OK"}],
                cfg,
                tools=None,
                max_tokens=16,
                timeout=15.0,
            )
            latency_ms = round((time.monotonic() - t0) * 1000)
            return {
                "ok": True,
                "provider": "ollama",
                "model": model,
                "latency_ms": latency_ms,
                "error": None,
            }
        except Exception as exc:
            latency_ms = round((time.monotonic() - t0) * 1000)
            err = _safe_error(exc)
            _mark_failure("ollama", err)
            return {
                "ok": False,
                "provider": "ollama",
                "model": model,
                "latency_ms": latency_ms,
                "error": err,
            }

    spec = PROVIDERS[pid]
    _, model = _provider_endpoint_and_model(pid, cfg)
    if spec.get("requires_key") and not _resolve_api_key(pid):
        return {
            "ok": False,
            "provider": pid,
            "model": model,
            "latency_ms": None,
            "error": f"{spec['env_var']} is not configured",
        }
    if pid == "custom" and not cfg.get("custom_base_url", "").strip():
        return {
            "ok": False,
            "provider": pid,
            "model": model,
            "latency_ms": None,
            "error": "custom_base_url is not configured",
        }

    t0 = time.monotonic()
    try:
        _openai_complete(
            pid,
            cfg,
            [{"role": "user", "content": "Reply OK"}],
            tools=None,
            max_tokens=16,
            timeout=15.0,
        )
        latency_ms = round((time.monotonic() - t0) * 1000)
        return {
            "ok": True,
            "provider": pid,
            "model": model,
            "latency_ms": latency_ms,
            "error": None,
        }
    except Exception as exc:
        latency_ms = round((time.monotonic() - t0) * 1000)
        err = _safe_error(exc)
        _mark_failure(pid, err)
        return {
            "ok": False,
            "provider": pid,
            "model": model,
            "latency_ms": latency_ms,
            "error": err,
        }
