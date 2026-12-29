"""Tests for explicit opt-in of optional LLM answer generation."""
from __future__ import annotations

import json

from assistant.qa import Section, _ask_model


def test_llm_settings_alone_do_not_enable_model(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "llama3.2:3b")
    monkeypatch.setenv("LLM_API_KEY", "test-key")
    monkeypatch.delenv("HR_ASSISTANT_USE_LLM", raising=False)

    def unexpected_call(*args, **kwargs):
        raise AssertionError("LLM must not be called without explicit opt-in")

    monkeypatch.setattr("assistant.llm.chat", unexpected_call)
    evidence = [(Section("13.1", "Probation", "13. Employment", "Probation lasts 6 months."), 1.0)]

    assert _ask_model("How long is probation?", evidence) is None


def test_llm_can_be_enabled_explicitly(monkeypatch):
    monkeypatch.setenv("HR_ASSISTANT_USE_LLM", "1")
    monkeypatch.setenv("LLM_BASE_URL", "http://localhost:11434/v1")
    monkeypatch.setenv("LLM_MODEL", "llama3.2:3b")

    def fake_chat(messages, **kwargs):
        return json.dumps({
            "answer": "Probation lasts 6 months.",
            "section": "13.1 Probation",
        })

    monkeypatch.setattr("assistant.llm.chat", fake_chat)
    evidence = [(Section("13.1", "Probation", "13. Employment", "Probation lasts 6 months."), 1.0)]

    result = _ask_model("How long is probation?", evidence)
    assert result == {
        "answer": "Probation lasts 6 months.",
        "section": "13.1 Probation",
    }
