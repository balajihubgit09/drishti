import io
import json
import urllib.error

from app import llm


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def test_no_key_means_no_call(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("must not call the network without a key")

    monkeypatch.setattr(llm.urllib.request, "urlopen", boom)
    assert llm.generate_sitrep({"x": 1}) is None


def test_successful_sitrep_sends_key_in_header_not_url(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "secret-key")
    seen = {}

    def fake_urlopen(req, timeout):
        seen["url"], seen["headers"], seen["timeout"] = req.full_url, dict(req.headers), timeout
        payload = {"candidates": [{"content": {"parts": [{"text": "  Situation: flooding.  "}]}}]}
        return FakeResponse(json.dumps(payload).encode())

    monkeypatch.setattr(llm.urllib.request, "urlopen", fake_urlopen)
    assert llm.generate_sitrep({"zones": 3}) == "Situation: flooding."
    assert "secret-key" not in seen["url"]
    assert seen["headers"]["X-goog-api-key"] == "secret-key"
    assert seen["timeout"] == llm.TIMEOUT_S


def test_failures_fall_back_to_none(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")

    def fail(*a, **k):
        raise urllib.error.URLError("offline")

    monkeypatch.setattr(llm.urllib.request, "urlopen", fail)
    assert llm.generate_sitrep({}) is None
    monkeypatch.setattr(llm.urllib.request, "urlopen", lambda *a, **k: FakeResponse(b'{"candidates": []}'))
    assert llm.generate_sitrep({}) is None


def test_invalid_model_name_rejected(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "k")
    monkeypatch.setenv("GEMINI_MODEL", "../../evil?x=")
    assert llm.generate_sitrep({}) is None
