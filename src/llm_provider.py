"""Provider-independent LLM client.

The application must not depend on any single vendor, so every provider is
reached over plain HTTP through one small adapter rather than through vendor
SDKs. Credentials come only from environment variables.

The contract that matters most here is the failure contract: when no provider
is configured, or a call fails, this module returns a response whose
``generated`` flag is ``False`` and whose text explains the situation. It
never returns invented prose that a caller could mistake for a model answer.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any

import requests

from config import settings

logger = logging.getLogger(__name__)

DEFAULT_BASE_URLS: dict[str, str] = {
    "openai": "https://api.openai.com/v1",
    "groq": "https://api.groq.com/openai/v1",
    "openrouter": "https://openrouter.ai/api/v1",
    "anthropic": "https://api.anthropic.com/v1",
    "gemini": "https://generativelanguage.googleapis.com/v1beta",
    "ollama": "http://localhost:11434",
}

OPENAI_COMPATIBLE: frozenset[str] = frozenset({"openai", "groq", "openrouter"})
SUPPORTED_PROVIDERS: tuple[str, ...] = (
    "none",
    "openai",
    "anthropic",
    "gemini",
    "groq",
    "openrouter",
    "ollama",
)


class LLMNotConfigured(RuntimeError):
    """Raised internally when no usable provider configuration exists."""


@dataclass
class LLMResponse:
    """The result of an answer attempt.

    ``generated`` is the load-bearing field: ``False`` means no language model
    produced this text, and the UI must present it as such.
    """

    text: str
    generated: bool
    provider: str = "none"
    model: str = ""
    error: str | None = None
    usage: dict[str, Any] = field(default_factory=dict)

    @property
    def failed(self) -> bool:
        return not self.generated


@dataclass(frozen=True)
class ProviderStatus:
    configured: bool
    provider: str
    model: str
    reason: str


def provider_status() -> ProviderStatus:
    """Describe the current configuration without making a network call."""
    cfg = settings.llm_settings()

    if cfg.provider in ("", "none"):
        return ProviderStatus(
            False,
            cfg.provider or "none",
            cfg.model,
            "LLM_PROVIDER is not set. The Copilot runs in evidence-only mode.",
        )
    if cfg.provider not in SUPPORTED_PROVIDERS:
        return ProviderStatus(
            False,
            cfg.provider,
            cfg.model,
            f"Unknown provider {cfg.provider!r}. Supported: "
            f"{', '.join(p for p in SUPPORTED_PROVIDERS if p != 'none')}.",
        )
    if not cfg.model:
        return ProviderStatus(
            False, cfg.provider, cfg.model, "LLM_MODEL is not set."
        )
    if cfg.provider != "ollama" and not cfg.api_key:
        return ProviderStatus(
            False, cfg.provider, cfg.model, f"LLM_API_KEY is not set for {cfg.provider}."
        )
    return ProviderStatus(True, cfg.provider, cfg.model, "Configured.")


def is_configured() -> bool:
    return provider_status().configured


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------


def generate(
    system_prompt: str,
    user_prompt: str,
    *,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMResponse:
    """Request a completion from the configured provider.

    Never raises for configuration or transport problems: those are returned
    as an ``LLMResponse`` with ``generated=False``.
    """
    status = provider_status()
    if not status.configured:
        return LLMResponse(
            text="",
            generated=False,
            provider=status.provider,
            error=status.reason,
        )

    cfg = settings.llm_settings()
    temp = cfg.temperature if temperature is None else temperature
    tokens = cfg.max_tokens if max_tokens is None else max_tokens

    try:
        if cfg.provider in OPENAI_COMPATIBLE:
            return _openai_compatible(cfg, system_prompt, user_prompt, temp, tokens)
        if cfg.provider == "anthropic":
            return _anthropic(cfg, system_prompt, user_prompt, temp, tokens)
        if cfg.provider == "gemini":
            return _gemini(cfg, system_prompt, user_prompt, temp, tokens)
        if cfg.provider == "ollama":
            return _ollama(cfg, system_prompt, user_prompt, temp, tokens)
        return LLMResponse(
            text="", generated=False, provider=cfg.provider,
            error=f"Unsupported provider {cfg.provider!r}.",
        )
    except requests.Timeout:
        return LLMResponse(
            text="", generated=False, provider=cfg.provider, model=cfg.model,
            error=f"The request timed out after {cfg.timeout}s.",
        )
    except requests.RequestException as exc:
        return LLMResponse(
            text="", generated=False, provider=cfg.provider, model=cfg.model,
            error=f"Network error contacting {cfg.provider}: {_redact(str(exc))}",
        )
    except Exception as exc:  # noqa: BLE001
        logger.exception("Unexpected LLM failure")
        return LLMResponse(
            text="", generated=False, provider=cfg.provider, model=cfg.model,
            error=f"Unexpected error: {_redact(str(exc))}",
        )


def _redact(message: str) -> str:
    """Remove anything key-shaped from an error before it reaches the UI."""
    cfg = settings.llm_settings()
    if cfg.api_key and cfg.api_key in message:
        message = message.replace(cfg.api_key, "***REDACTED***")
    return message


def _base_url(cfg, provider: str) -> str:
    return (cfg.base_url or DEFAULT_BASE_URLS[provider]).rstrip("/")


def _http_error(provider: str, model: str, response: requests.Response) -> LLMResponse:
    detail = response.text[:300] if response.text else ""
    hint = ""
    if response.status_code in (401, 403):
        hint = " Check LLM_API_KEY in your .env file."
    elif response.status_code == 404:
        hint = f" Check that LLM_MODEL={model!r} is valid for this provider."
    elif response.status_code == 429:
        hint = " Rate limit reached; wait and retry."
    return LLMResponse(
        text="", generated=False, provider=provider, model=model,
        error=f"{provider} returned HTTP {response.status_code}.{hint} {_redact(detail)}".strip(),
    )


# --------------------------------------------------------------------------
# Adapters
# --------------------------------------------------------------------------


def _openai_compatible(cfg, system: str, user: str, temp: float, tokens: int) -> LLMResponse:
    url = f"{_base_url(cfg, cfg.provider)}/chat/completions"
    headers = {
        "Authorization": f"Bearer {cfg.api_key}",
        "Content-Type": "application/json",
    }
    if cfg.provider == "openrouter":
        headers["X-Title"] = "AgriSearch Intelligence"

    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "temperature": temp,
        "max_tokens": tokens,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout)
    if response.status_code != 200:
        return _http_error(cfg.provider, cfg.model, response)

    data = response.json()
    choices = data.get("choices") or []
    if not choices:
        return LLMResponse(
            text="", generated=False, provider=cfg.provider, model=cfg.model,
            error="The provider returned no choices.",
        )
    message = choices[0].get("message") or {}
    text = (message.get("content") or "").strip()
    usage = data.get("usage", {}) or {}

    error = None
    if not text:
        error = _diagnose_empty_message(choices[0], message, usage, tokens)

    return LLMResponse(
        text=text,
        generated=bool(text),
        provider=cfg.provider,
        model=cfg.model,
        error=error,
        usage=usage,
    )


def _diagnose_empty_message(
    choice: dict, message: dict, usage: dict, requested_tokens: int
) -> str:
    """Explain *why* a 200 response carried no answer text.

    Reasoning models (Groq's ``gpt-oss`` family, for example) spend internal
    reasoning tokens from the same ``max_tokens`` budget before emitting any
    answer. A budget that is too small therefore returns HTTP 200 with an
    empty ``content`` and the reasoning in a separate field. Reporting that
    as "empty message" sends the user hunting for a broken key, so name the
    real cause and the fix.
    """
    reasoning_tokens = (usage.get("completion_tokens_details") or {}).get(
        "reasoning_tokens", 0
    )
    finish_reason = choice.get("finish_reason")
    has_reasoning = bool((message.get("reasoning") or "").strip()) or reasoning_tokens

    if has_reasoning and finish_reason == "length":
        return (
            f"The model used its entire {requested_tokens}-token budget on internal "
            f"reasoning ({reasoning_tokens} reasoning tokens) and emitted no answer. "
            "This is a reasoning model: raise LLM_MAX_TOKENS in .env (1600 or more) "
            "or choose a non-reasoning model."
        )
    if finish_reason == "length":
        return (
            f"The answer was cut off at the {requested_tokens}-token limit before any "
            "text was returned. Raise LLM_MAX_TOKENS in .env."
        )
    if finish_reason in {"content_filter", "safety"}:
        return f"The provider withheld the answer (finish_reason={finish_reason!r})."
    return (
        "The provider returned an empty message"
        + (f" (finish_reason={finish_reason!r})." if finish_reason else ".")
    )


def _anthropic(cfg, system: str, user: str, temp: float, tokens: int) -> LLMResponse:
    url = f"{_base_url(cfg, 'anthropic')}/messages"
    headers = {
        "x-api-key": cfg.api_key,
        "anthropic-version": "2023-06-01",
        "Content-Type": "application/json",
    }
    payload = {
        "model": cfg.model,
        "system": system,
        "messages": [{"role": "user", "content": user}],
        "temperature": temp,
        "max_tokens": tokens,
    }

    response = requests.post(url, headers=headers, json=payload, timeout=cfg.timeout)
    if response.status_code != 200:
        return _http_error("anthropic", cfg.model, response)

    data = response.json()
    blocks = data.get("content") or []
    text = "".join(b.get("text", "") for b in blocks if b.get("type") == "text").strip()
    return LLMResponse(
        text=text,
        generated=bool(text),
        provider="anthropic",
        model=cfg.model,
        error=None if text else "The provider returned no text content.",
        usage=data.get("usage", {}) or {},
    )


def _gemini(cfg, system: str, user: str, temp: float, tokens: int) -> LLMResponse:
    url = f"{_base_url(cfg, 'gemini')}/models/{cfg.model}:generateContent"
    payload = {
        "systemInstruction": {"parts": [{"text": system}]},
        "contents": [{"role": "user", "parts": [{"text": user}]}],
        "generationConfig": {"temperature": temp, "maxOutputTokens": tokens},
    }

    response = requests.post(
        url,
        headers={"Content-Type": "application/json", "x-goog-api-key": cfg.api_key},
        json=payload,
        timeout=cfg.timeout,
    )
    if response.status_code != 200:
        return _http_error("gemini", cfg.model, response)

    data = response.json()
    candidates = data.get("candidates") or []
    if not candidates:
        return LLMResponse(
            text="", generated=False, provider="gemini", model=cfg.model,
            error="The provider returned no candidates; the prompt may have been blocked.",
        )
    parts = (candidates[0].get("content") or {}).get("parts") or []
    text = "".join(p.get("text", "") for p in parts).strip()
    return LLMResponse(
        text=text,
        generated=bool(text),
        provider="gemini",
        model=cfg.model,
        error=None if text else "The provider returned an empty response.",
        usage=data.get("usageMetadata", {}) or {},
    )


def _ollama(cfg, system: str, user: str, temp: float, tokens: int) -> LLMResponse:
    url = f"{_base_url(cfg, 'ollama')}/api/chat"
    payload = {
        "model": cfg.model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        "stream": False,
        "options": {"temperature": temp, "num_predict": tokens},
    }

    try:
        response = requests.post(url, json=payload, timeout=cfg.timeout)
    except requests.ConnectionError:
        return LLMResponse(
            text="", generated=False, provider="ollama", model=cfg.model,
            error=(
                f"Could not reach Ollama at {_base_url(cfg, 'ollama')}. "
                "Is it running? Start it with `ollama serve`."
            ),
        )

    if response.status_code != 200:
        return _http_error("ollama", cfg.model, response)

    data = response.json()
    text = (data.get("message") or {}).get("content", "").strip()
    return LLMResponse(
        text=text,
        generated=bool(text),
        provider="ollama",
        model=cfg.model,
        error=None if text else "Ollama returned an empty message.",
        usage={
            "prompt_tokens": data.get("prompt_eval_count"),
            "completion_tokens": data.get("eval_count"),
        },
    )


# --------------------------------------------------------------------------
# Connectivity check
# --------------------------------------------------------------------------


def test_connection() -> LLMResponse:
    """A minimal live call, for the setup check script and the UI.

    ``max_tokens`` is deliberately not minimal. Reasoning models spend
    internal reasoning tokens from this same budget before emitting any
    answer, so a 16-token test would report a working provider as broken.
    """
    return generate(
        "You are a connection test. Reply with exactly: OK",
        "Reply with exactly: OK",
        max_tokens=512,
        temperature=0.0,
    )
