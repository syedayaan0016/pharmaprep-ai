"""Production-path AI adapter.

Provider implementations live in ``answers.py`` (stdlib only) so the on-device
and production paths never drift; this module only picks one from Settings.
"""
from app.config import settings
from app.services.answers import (
    AnswerProvider, OfflineProvider, OpenAICompatibleProvider,
)


class LocalTemplateProvider(OfflineProvider):
    """Kept for the production provider name; behaviour is the shared offline outline."""

    name = "local-template"


def get_provider(provider_override: str | None = None) -> AnswerProvider:
    provider = provider_override or settings.ai_provider
    if provider in {"http", "openai_compatible"} and settings.ai_endpoint and settings.ai_api_key:
        return OpenAICompatibleProvider(settings.ai_endpoint, settings.ai_api_key, settings.ai_model)
    return LocalTemplateProvider()
