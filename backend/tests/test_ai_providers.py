"""AI provider prompts and response parsing, without any network access."""
import json
import urllib.error

import pytest

from app.services import answers


class FakeResponse:
    def __init__(self, payload):
        self._payload = json.dumps(payload).encode()

    def read(self):
        return self._payload

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        return False


def fake_urlopen(monkeypatch, payload=None, error=None):
    captured = {}

    def fake(request, timeout=None):
        captured["url"] = request.full_url
        captured["body"] = json.loads(request.data.decode())
        captured["headers"] = dict(request.header_items())
        if error is not None:
            raise error
        return FakeResponse(payload)

    monkeypatch.setattr(answers.urllib.request, "urlopen", fake)
    return captured


def completion(text):
    return {"choices": [{"message": {"content": text}}]}


def test_prompt_carries_question_context_and_safety_rules():
    messages = answers.build_messages(
        {"text": "Explain the mechanism of atropine.", "qtype": "short", "marks": 5},
        "Pharmacology",
    )
    system, user = messages[0]["content"], messages[1]["content"]
    assert "never invent references" in system.lower()
    assert "CONFIDENCE: HIGH" in system and "CONFIDENCE: LOW" in system
    assert "Pharmacology" in user
    assert "atropine" in user
    assert "Marks: 5.0" in user


def test_prompt_accepts_production_question_keys():
    user = answers.build_messages(
        {"text": "Define bioavailability.", "q_type": "definition", "marks": None},
        "Pharmaceutics",
    )[1]["content"]
    assert "Type: definition" in user
    assert "Marks: not specified" in user


def test_online_provider_posts_to_chat_completions_and_parses_answer(monkeypatch):
    captured = fake_urlopen(monkeypatch, completion("Aspirin inhibits COX.\nCONFIDENCE: HIGH"))
    provider = answers.OpenAICompatibleProvider("https://ai.example/v1", "sk-test", "model-x")
    text, uncertain = provider.generate(
        {"text": "Define aspirin.", "qtype": "short", "marks": 5}, "Pharmacology")

    assert text == "Aspirin inhibits COX."
    assert uncertain is False
    assert captured["url"] == "https://ai.example/v1/chat/completions"
    assert captured["body"]["model"] == "model-x"
    assert captured["headers"]["Authorization"] == "Bearer sk-test"


def test_full_endpoint_url_is_not_doubled(monkeypatch):
    captured = fake_urlopen(monkeypatch, completion("Answer\nCONFIDENCE: HIGH"))
    provider = answers.OpenAICompatibleProvider(
        "https://ai.example/v1/chat/completions/", "k", "")
    provider.generate({"text": "Q", "qtype": "short"}, "S")
    assert captured["url"] == "https://ai.example/v1/chat/completions"
    assert "model" not in captured["body"]


def test_low_confidence_is_flagged_and_marker_removed(monkeypatch):
    fake_urlopen(monkeypatch, completion("Maybe this.\nCONFIDENCE: LOW"))
    text, uncertain = answers.OpenAICompatibleProvider("https://ai.example", "k").generate(
        {"text": "Q", "qtype": "short"}, "S")
    assert uncertain is True
    assert "CONFIDENCE" not in text
    assert "verify before use" in text.lower()


def test_missing_confidence_counts_as_uncertain(monkeypatch):
    fake_urlopen(monkeypatch, completion("An answer without a marker."))
    text, uncertain = answers.OpenAICompatibleProvider("https://ai.example", "k").generate(
        {"text": "Q", "qtype": "short"}, "S")
    assert uncertain is True
    assert "verify before use" in text.lower()


def test_http_error_becomes_readable_runtime_error(monkeypatch):
    error = urllib.error.HTTPError("https://ai.example", 401, "Unauthorized", {}, None)
    fake_urlopen(monkeypatch, error=error)
    with pytest.raises(RuntimeError, match="HTTP 401") as caught:
        answers.OpenAICompatibleProvider("https://ai.example", "sk-secret").generate(
            {"text": "Q", "qtype": "short"}, "S")
    assert "sk-secret" not in str(caught.value)


def test_malformed_response_is_rejected(monkeypatch):
    fake_urlopen(monkeypatch, {"unexpected": True})
    with pytest.raises(RuntimeError, match="unexpected response"):
        answers.OpenAICompatibleProvider("https://ai.example", "k").generate(
            {"text": "Q", "qtype": "short"}, "S")


def test_empty_answer_is_rejected(monkeypatch):
    fake_urlopen(monkeypatch, completion("   \nCONFIDENCE: HIGH"))
    with pytest.raises(RuntimeError, match="empty answer"):
        answers.OpenAICompatibleProvider("https://ai.example", "k").generate(
            {"text": "Q", "qtype": "short"}, "S")


def test_provider_selection_falls_back_without_a_key(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider, note = answers.get_provider({"ai_provider": "openai_compatible"})
    assert provider.name == "offline"
    assert "no server-side key" in note


def test_provider_selection_uses_the_key_when_present(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-env")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://ai.example/v1")
    provider, note = answers.get_provider({"ai_provider": "openai_compatible"})
    assert provider.name == "openai_compatible"
    assert provider.url == "https://ai.example/v1/chat/completions"
    assert note == ""


def test_offline_provider_never_claims_certainty():
    provider = answers.OfflineProvider()
    for question in (
        {"text": "Define aspirin.", "qtype": "short", "marks": 2.5},
        {"text": "Compare A and B.", "qtype": "difference", "marks": 5},
        {"text": "Pick one.", "qtype": "mcq", "marks": 1},
    ):
        text, uncertain = provider.generate(question, "Pharmacology")
        assert uncertain is True
        assert "verify every point" in text.lower()
