"""Tests for Ultron Hybrid Brain router, scan_laptop, VISION_KEEP, and _port_open."""

from __future__ import annotations

import importlib
import json
import os
import sqlite3

import httpx
import pytest

from ultron.server import pc_control, ultron_hybrid


@pytest.fixture(autouse=True)
def _isolated_hybrid_env(tmp_path, monkeypatch):
    monkeypatch.setenv("OPENJARVIS_HOME", str(tmp_path))
    monkeypatch.setattr(ultron_hybrid, "get_config_dir", lambda: tmp_path)
    monkeypatch.setattr(ultron_hybrid, "_omniroute_sqlite_paths", lambda: [])
    for k in (
        "GROQ_API_KEY",
        "GEMINI_API_KEY",
        "GOOGLE_API_KEY",
        "CEREBRAS_API_KEY",
        "OPENROUTER_API_KEY",
        "NVIDIA_API_KEY",
        "MISTRAL_API_KEY",
        "ULTRON_CUSTOM_API_KEY",
    ):
        monkeypatch.delenv(k, raising=False)
    ultron_hybrid._COOLDOWN.clear()
    ultron_hybrid._LAST_LATENCY_MS.clear()
    ultron_hybrid._LAST_ERROR.clear()
    ultron_hybrid._LAST_SERVED = None
    yield


def test_is_private_query():
    assert ultron_hybrid.is_private_query("check my email inbox")
    assert ultron_hybrid.is_private_query("scan my laptop for errors")
    assert ultron_hybrid.is_private_query("what is on my screen right now")
    assert ultron_hybrid.is_private_query("remember my wifi password")
    assert ultron_hybrid.is_private_query("show app usage today")
    assert not ultron_hybrid.is_private_query("What is the capital of France?")
    assert not ultron_hybrid.is_private_query("Explain Python async generators")


def test_update_hybrid_config_preserves_unrelated_env_and_hides_secrets(
    tmp_path,
):
    env_file = tmp_path / "cloud-keys.env"
    env_file.write_text(
        "# Keep comments\nGMAIL_ADDRESS=user@gmail.com\nGROQ_API_KEY=old-key\n",
        encoding="utf-8",
    )

    status = ultron_hybrid.update_hybrid_config(
        {
            "mode": "cloud_first",
            "local_model": "qwen3.5:4b",
            "privacy_local": True,
            "zero_key_cloud": False,
            "custom_base_url": "https://api.example.com/v1",
            "custom_model": "free-model",
            "api_keys": {"groq": "gsk-secret-12345678", "gemini": "AIza-test"},
        }
    )

    assert status["mode"] == "cloud_first"
    assert status["local_model"] == "qwen3.5:4b"
    assert status["zero_key_cloud"] is False
    assert os.environ["GROQ_API_KEY"] == "gsk-secret-12345678"
    assert os.environ["GEMINI_API_KEY"] == "AIza-test"

    raw_env = env_file.read_text(encoding="utf-8")
    assert "# Keep comments" in raw_env
    assert "GMAIL_ADDRESS=user@gmail.com" in raw_env
    assert "GROQ_API_KEY=gsk-secret-12345678" in raw_env
    assert "GEMINI_API_KEY=AIza-test" in raw_env

    status_json = json.dumps(status)
    assert "gsk-secret-12345678" not in status_json
    assert "AIza-test" not in status_json

    groq_entry = next(p for p in status["providers"] if p["id"] == "groq")
    assert groq_entry["configured"] is True

    cleared = ultron_hybrid.update_hybrid_config({"api_keys": {"groq": ""}})
    assert "GROQ_API_KEY" not in os.environ
    assert "GROQ_API_KEY=" not in env_file.read_text(encoding="utf-8")
    groq_cleared = next(p for p in cleared["providers"] if p["id"] == "groq")
    assert groq_cleared["configured"] is False


def test_omniroute_has_cloud_sqlite(tmp_path, monkeypatch):
    db_file = tmp_path / "storage.sqlite"
    conn = sqlite3.connect(db_file)
    conn.execute(
        "CREATE TABLE provider_connections "
        "(id TEXT PRIMARY KEY, provider TEXT NOT NULL, is_active INTEGER DEFAULT 1)"
    )
    conn.execute("INSERT INTO provider_connections VALUES ('1', 'ollama-local', 1)")
    conn.commit()
    conn.close()

    monkeypatch.setattr(ultron_hybrid, "_omniroute_sqlite_paths", lambda: [db_file])
    monkeypatch.setattr(ultron_hybrid, "_tcp_open", lambda *a, **kw: False)
    assert ultron_hybrid.omniroute_has_cloud() is False

    conn = sqlite3.connect(db_file)
    conn.execute("INSERT INTO provider_connections VALUES ('2', 'groq', 1)")
    conn.commit()
    conn.close()
    assert ultron_hybrid.omniroute_has_cloud() is True


def test_private_query_never_hits_pollinations(monkeypatch):
    called_urls: list[str] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        called_urls.append(url)
        return httpx.Response(
            200,
            json={
                "message": {
                    "role": "assistant",
                    "content": "<think>secret</think>Local answer.",
                    "tool_calls": [
                        {
                            "function": {
                                "name": "scan_laptop",
                                "arguments": {"verbose": True},
                            }
                        }
                    ],
                }
            },
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(ultron_hybrid.httpx, "post", fake_post)
    monkeypatch.setattr(ultron_hybrid, "omniroute_has_cloud", lambda: False)

    msg, label = ultron_hybrid.chat_complete(
        [{"role": "user", "content": "check my email"}],
        tools=[{"type": "function", "function": {"name": "scan_laptop"}}],
        is_private=True,
    )

    assert len(called_urls) == 1
    assert called_urls[0].endswith("/api/chat")
    assert label.startswith("ollama:")
    assert msg["content"] == "Local answer."
    assert msg["tool_calls"][0]["function"]["name"] == "scan_laptop"
    assert msg["tool_calls"][0]["function"]["arguments"] == '{"verbose": true}'


def test_ollama_payload_and_cooldown_fallback(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "gsk-test-key")
    monkeypatch.setattr(ultron_hybrid, "omniroute_has_cloud", lambda: False)
    calls: list[tuple[str, dict]] = []

    def fake_post(url, json=None, headers=None, timeout=None):
        calls.append((url, json or {}))
        if "groq.com" in url:
            return httpx.Response(
                429,
                json={"error": "rate limited"},
                request=httpx.Request("POST", url),
            )
        if "pollinations.ai" in url:
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "Pollinations OK",
                            }
                        }
                    ]
                },
                request=httpx.Request("POST", url),
            )
        raise AssertionError(f"Unexpected URL {url}")

    monkeypatch.setattr(ultron_hybrid.httpx, "post", fake_post)

    msg, label = ultron_hybrid.chat_complete(
        [{"role": "user", "content": "Tell me a fun fact"}],
    )
    assert msg["content"] == "Pollinations OK"
    assert label == "pollinations:openai"
    assert "groq" in ultron_hybrid._COOLDOWN
    assert ultron_hybrid.last_status()["provider"] == "pollinations"

    # Second call should skip groq immediately because it is in cooldown.
    calls.clear()
    msg2, _ = ultron_hybrid.chat_complete(
        [{"role": "user", "content": "Another fun fact"}],
    )
    assert msg2["content"] == "Pollinations OK"
    assert all("groq.com" not in u for u, _ in calls)


def test_local_only_streams_and_strips_think(monkeypatch):
    ultron_hybrid.update_hybrid_config({"mode": "local_only"})
    captured_body: dict = {}

    class FakeStreamResp:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def raise_for_status(self):
            pass

        def iter_lines(self):
            yield json.dumps({"message": {"content": "<thi"}})
            yield json.dumps({"message": {"content": "nk>hidden</think>Hello"}})
            yield json.dumps({"message": {"content": " world"}})
            yield json.dumps(
                {
                    "message": {
                        "content": "",
                        "tool_calls": [
                            {
                                "function": {
                                    "name": "system_status",
                                    "arguments": {"x": 1},
                                }
                            }
                        ],
                    },
                    "done": True,
                }
            )

    def fake_stream(method, url, json=None, headers=None, timeout=None):
        captured_body.update(json or {})
        return FakeStreamResp()

    monkeypatch.setattr(ultron_hybrid.httpx, "stream", fake_stream)

    gen = ultron_hybrid.chat_stream(
        [{"role": "user", "content": "hi"}],
        tools=[{"type": "function", "function": {"name": "system_status"}}],
        max_tokens=300,
    )
    chunks: list[tuple[str, str]] = []
    while True:
        try:
            chunks.append(next(gen))
        except StopIteration as stop:
            final_msg, final_label = stop.value
            break

    assert "".join(d for d, _ in chunks) == "Hello world"
    assert final_label.startswith("ollama:")
    assert final_msg["content"] == "Hello world"
    assert final_msg["tool_calls"][0]["function"]["arguments"] == '{"x": 1}'
    assert captured_body["think"] is False
    assert captured_body["keep_alive"] == "10m"
    assert captured_body["options"] == {"num_ctx": 8192, "num_predict": 300}


def test_test_provider_unconfigured_and_success(monkeypatch):
    res_missing = ultron_hybrid.test_provider("groq")
    assert res_missing["ok"] is False
    assert "GROQ_API_KEY" in res_missing["error"]

    monkeypatch.setenv("GROQ_API_KEY", "gsk-secret-value")

    def fake_post(url, json=None, headers=None, timeout=None):
        return httpx.Response(
            200,
            json={"choices": [{"message": {"role": "assistant", "content": "OK"}}]},
            request=httpx.Request("POST", url),
        )

    monkeypatch.setattr(ultron_hybrid.httpx, "post", fake_post)
    res_ok = ultron_hybrid.test_provider("groq")
    assert res_ok["ok"] is True
    assert res_ok["provider"] == "groq"
    assert res_ok["error"] is None
    assert isinstance(res_ok["latency_ms"], int)


def test_scan_laptop_tool(monkeypatch):
    assert "scan_laptop" in pc_control.NAMES
    monkeypatch.setenv("GROQ_API_KEY", "super-secret-value-never-leak")
    monkeypatch.setattr(pc_control, "_dir_size", lambda p, c: (1024 * 1024, 3))
    monkeypatch.setattr(pc_control, "_startup_entries", lambda: [])
    monkeypatch.setattr(pc_control, "_recent_windows_errors", lambda n=5: [])

    result = pc_control.run("scan_laptop", {}, "scan my laptop")
    assert isinstance(result, dict)
    for key in (
        "os",
        "cpu",
        "ram",
        "disk_c",
        "battery",
        "top_memory_processes",
        "startup_apps",
        "temp_bloat",
        "recent_system_errors",
        "ultron_health",
    ):
        assert key in result

    keys_status = result["ultron_health"]["cloud_keys_configured"]
    assert keys_status["groq"] is True
    assert all(isinstance(v, bool) for v in keys_status.values())
    assert "super-secret-value-never-leak" not in json.dumps(result)


def test_vision_keep_default_5m(monkeypatch):
    monkeypatch.delenv("ULTRON_VISION_KEEP", raising=False)
    from ultron.server import assistant_tools

    reloaded = importlib.reload(assistant_tools)
    assert reloaded.VISION_KEEP == "5m"


def test_desktop_port_open_checks_both_loopbacks(monkeypatch):
    from ultron import ultron_desktop

    attempted: list[tuple[str, int]] = []

    class DummySock:
        def close(self):
            pass

    def fake_create_conn(addr, timeout=None):
        attempted.append(addr)
        if addr[0] == "127.0.0.1":
            raise OSError("ipv4 closed")
        return DummySock()

    monkeypatch.setattr(ultron_desktop.socket, "create_connection", fake_create_conn)
    assert ultron_desktop._port_open(5173) is True
    assert attempted == [("127.0.0.1", 5173), ("localhost", 5173)]

    attempted.clear()

    def fake_both_fail(addr, timeout=None):
        attempted.append(addr)
        raise OSError("closed")

    monkeypatch.setattr(ultron_desktop.socket, "create_connection", fake_both_fail)
    assert ultron_desktop._port_open(20128) is False
    assert attempted == [("127.0.0.1", 20128), ("localhost", 20128)]


def test_ultron_brain_allows_same_port_origin_and_blocks_evil_origin():
    from fastapi import FastAPI
    from fastapi.testclient import TestClient

    from ultron.server.ultron_brain import ultron_router

    app = FastAPI()
    app.include_router(ultron_router)
    client = TestClient(app, base_url="http://127.0.0.1:8000")

    r_same = client.post(
        "/v1/ultron/hybrid",
        headers={"Origin": "http://127.0.0.1:8000", "Host": "127.0.0.1:8000"},
        json={},
    )
    assert r_same.status_code == 200

    r_evil = client.post(
        "/v1/ultron/hybrid",
        headers={"Origin": "https://evil.example", "Host": "127.0.0.1:8000"},
        json={},
    )
    assert r_evil.status_code == 403
    assert r_evil.json()["detail"] == "Origin not allowed"
