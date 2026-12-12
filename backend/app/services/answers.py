"""Replaceable AI provider adapters shared by the on-device and production paths.

The offline adapter produces a clearly-labelled outline - it never claims to be
AI-generated fact and marks every draft as requiring verification. The online
adapter speaks the OpenAI-compatible chat-completions protocol; the API key is
only ever read server-side.
"""
from __future__ import annotations

import json
import os
import urllib.error
import urllib.request

CONFIDENCE_HIGH = "CONFIDENCE: HIGH"
CONFIDENCE_LOW = "CONFIDENCE: LOW"

SYSTEM_PROMPT = (
    "You are a pharmacy exam answer assistant for B.Pharm students. "
    "Answer only from established pharmaceutical science. Never invent references, "
    "citations, page numbers, guidelines or statistics. If the question is unclear "
    "or the text looks corrupted, say what is missing instead of guessing. "
    "Match the depth to the marks: about 2.5 marks is a short definition with 2-3 "
    "key points; 5 marks is a structured half-page answer; 10 or more marks is a "
    "full answer with mechanism, examples and conclusion. Use headings and numbered "
    "points. For difference questions use a markdown table. For MCQs give the correct "
    "option and why the others are wrong. For fill-in-the-blank questions complete "
    "the statement. Mention a drug class, mechanism, equation or example only when "
    f"confident it is correct. End with exactly one line: {CONFIDENCE_HIGH} or {CONFIDENCE_LOW}."
)


def _question_type(question: dict) -> str:
    return str(question.get("qtype") or question.get("q_type") or "short").lower()


def _marks(question: dict) -> float | None:
    value = question.get("marks")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def build_messages(question: dict, subject: str) -> list[dict]:
    """Prompt for one question. Pure function so it can be tested without network."""
    marks = _marks(question)
    user = (
        f"Subject: {subject}\n"
        f"Question: {question['text'].strip()}\n"
        f"Type: {_question_type(question)}\n"
        f"Marks: {marks if marks is not None else 'not specified'}"
    )
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user},
    ]


def parse_completion(data: dict) -> tuple[str, bool]:
    """Extract (answer, uncertain) from an OpenAI-compatible response."""
    try:
        text = str(data["choices"][0]["message"]["content"]).strip()
    except (KeyError, IndexError, TypeError):
        raise RuntimeError("AI provider returned an unexpected response") from None
    if not text:
        raise RuntimeError("AI provider returned an empty answer")
    upper = text.upper()
    uncertain = CONFIDENCE_LOW in upper or CONFIDENCE_HIGH not in upper
    text = "\n".join(line for line in text.splitlines() if "CONFIDENCE:" not in line.upper()).strip()
    if not text:
        raise RuntimeError("AI provider returned an empty answer")
    if uncertain:
        text += "\n\n[Provider flagged low confidence or gave none - verify before use.]"
    return text, uncertain


class AnswerProvider:
    name = "base"

    def generate(self, question: dict, subject: str) -> tuple[str, bool]:
        raise NotImplementedError


class OfflineProvider(AnswerProvider):
    """Deterministic on-device outline. No network calls, no fabricated facts."""

    name = "offline"

    def generate(self, question: dict, subject: str) -> tuple[str, bool]:
        marks = _marks(question) or 5
        qtype = _question_type(question)
        text = question["text"].strip()
        lead = "On-device draft outline - verify every point against your course material.\n\n"
        if qtype == "mcq":
            body = (
                "Correct option: [check against your question paper or textbook]\n"
                "Reason: [write the pharmacological/pharmaceutical principle here]\n"
                "Why the other options are incorrect: [add concise notes]"
            )
        elif qtype == "fill_blank":
            body = (
                "Answer: [fill from your lecture notes]\n"
                "Context: [add one sentence explaining the completed statement]"
            )
        elif qtype == "difference":
            body = (
                "Introduction: [one-line context]\n"
                "| Aspect | First item | Second item |\n"
                "| --- | --- | --- |\n"
                "| Definition | [add] | [add] |\n"
                "| Mechanism | [add] | [add] |\n"
                "| Clinical/pharmaceutical relevance | [add] | [add] |\n"
                "Key takeaway: [add]"
            )
        elif marks <= 2.5:
            body = (
                "Definition: [add from your notes]\n"
                "Essential points:\n  1. [add]\n  2. [add]\n"
                "Example: [add a relevant example]"
            )
        elif marks <= 5:
            body = (
                "Introduction: [one sentence of context]\n"
                "Definition: [add from your notes]\n"
                "Key points:\n  1. [add]\n  2. [add]\n  3. [add]\n"
                "Example / diagram: [add if relevant]\n"
                "Conclusion: [one sentence]"
            )
        else:
            body = (
                "Introduction: [context and scope]\n"
                "Principle / mechanism: [explain the underlying science]\n"
                "Detailed explanation:\n  1. [add]\n  2. [add]\n  3. [add]\n"
                "Reactions / equations / procedure: [add where applicable]\n"
                "Examples / diagrams: [add where applicable]\n"
                "Conclusion: [link back to the question]"
            )
        return lead + f"Question: {text[:180]}\nSubject: {subject}\n\n" + body, True


class OpenAICompatibleProvider(AnswerProvider):
    """Works with any OpenAI-compatible endpoint; the key stays server-side."""

    name = "openai_compatible"

    def __init__(self, base_url: str, api_key: str, model: str = "") -> None:
        base = base_url.rstrip("/")
        self.url = base if base.endswith("/chat/completions") else base + "/chat/completions"
        self.api_key = api_key
        self.model = model

    def generate(self, question: dict, subject: str) -> tuple[str, bool]:
        payload: dict = {"messages": build_messages(question, subject), "temperature": 0.2}
        if self.model:
            payload["model"] = self.model
        request = urllib.request.Request(
            self.url,
            data=json.dumps(payload).encode(),
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=45) as response:
                data = json.loads(response.read().decode())
        except urllib.error.HTTPError as exc:
            raise RuntimeError(f"AI provider rejected the request (HTTP {exc.code})") from None
        except urllib.error.URLError:
            raise RuntimeError("AI provider is unreachable") from None
        except (ValueError, UnicodeDecodeError):
            raise RuntimeError("AI provider returned invalid JSON") from None
        return parse_completion(data)


def get_provider(config: dict) -> tuple[AnswerProvider, str]:
    requested = config.get("ai_provider", "offline")
    if requested == "openai_compatible":
        key = os.environ.get("OPENAI_API_KEY", "")
        if key:
            return (
                OpenAICompatibleProvider(
                    os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                    key,
                    os.environ.get("OPENAI_MODEL", "gpt-4o-mini"),
                ),
                "",
            )
        return OfflineProvider(), (
            "AI provider is configured as openai_compatible but no server-side key is set; "
            "on-device outlines were generated instead."
        )
    return OfflineProvider(), ""
