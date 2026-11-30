'''
File:   settings_models.py
Brief:  Pydantic models for AI provider/chat settings (AppSettings.ai).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.0.0

Lenient on purpose: a single junk value in settings.json must degrade to a
sane default instead of invalidating the whole file (load_app_settings
falls back to factory defaults whenever validation raises). Every
validator below therefore normalizes or drops, never raises.
'''

from __future__ import annotations

import uuid
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

from brickgen.services.ai.llm.types import PROTOCOL_DEFAULT_BASE_URLS

PROTOCOLS: tuple[str, ...] = (
    "openai_compatible",
    "anthropic",
    "google_gemini",
)

DEFAULT_TEMPERATURE = 0.7
MAX_TEMPERATURE = 2.0


def default_base_url(protocol: str) -> str:
    '''Return the documented API root for a protocol.

    Unknown protocols fall back to the OpenAI-compatible default (they are
    normalized to it anyway).
    '''
    fallback = PROTOCOL_DEFAULT_BASE_URLS["openai_compatible"]
    return PROTOCOL_DEFAULT_BASE_URLS.get(protocol, fallback)


def _coerce_bool(value: Any) -> bool:
    '''Coerce arbitrary JSON junk to a bool without raising.'''
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in ("true", "1", "yes", "on"):
            return True
        if lowered in ("false", "0", "no", "off", ""):
            return False
        return False
    if isinstance(value, (int, float)):
        return bool(value)
    return False


def _coerce_int_or_none(value: Any) -> Optional[int]:
    '''Coerce arbitrary JSON junk to a non-negative int or None.'''
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float):
        return int(value) if value >= 0 else None
    if isinstance(value, str):
        try:
            parsed = int(value.strip())
        except ValueError:
            return None
        return parsed if parsed >= 0 else None
    return None


class AiModelInfo(BaseModel):
    '''One model advertised by a provider (fetched or hand-added).

    Attributes:
        model_id: Provider-side id sent as the request's model name.
        display_name: Human-readable name (falls back to the id).
        supports_tools: The model accepts tool/function calls.
        supports_vision: The model accepts images (screenshots).
        context_tokens: Informational context window from the provider.
        max_output_tokens: Output cap sent with every request.
        reasoning_support: Manual reasoning-capability override (see
            ``llm.reasoning``; None = auto-detect from the model id).
    '''

    model_id: str = ""
    display_name: str = ""
    supports_tools: bool = False
    supports_vision: bool = False
    context_tokens: Optional[int] = None
    max_output_tokens: Optional[int] = None
    reasoning_support: Optional[str] = None

    @field_validator("model_id", "display_name", mode="before")
    @classmethod
    def _coerce_str(cls, value: object) -> str:
        '''Normalize non-string ids to plain strings.'''
        return value if isinstance(value, str) else str(value or "")

    @field_validator("supports_tools", "supports_vision", mode="before")
    @classmethod
    def _coerce_flags(cls, value: object) -> bool:
        '''Lenient bool coercion for the capability flags.'''
        return _coerce_bool(value)

    @field_validator("context_tokens", "max_output_tokens", mode="before")
    @classmethod
    def _coerce_tokens(cls, value: object) -> Optional[int]:
        '''Lenient int coercion for the token limits.'''
        return _coerce_int_or_none(value)

    @field_validator("reasoning_support", mode="before")
    @classmethod
    def _coerce_reasoning(cls, value: object) -> Optional[str]:
        '''Keep only the known manual capability values (None = auto).'''
        from brickgen.services.ai.llm.reasoning import MANUAL_SUPPORT_VALUES

        if isinstance(value, str) and value in MANUAL_SUPPORT_VALUES:
            return value
        return None


class AiProvider(BaseModel):
    '''One configured provider endpoint with its fetched model catalogue.

    Attributes:
        id: Stable uuid hex used by references (active provider).
        label: Display name in the UI.
        protocol: Wire protocol (openai_compatible / anthropic /
            google_gemini).
        base_url: API root; empty means the protocol default.
        api_key: Credential, stored as given (plaintext by design).
        models: Cached model catalogue from the last fetch.
    '''

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    label: str = "Provider"
    protocol: str = "openai_compatible"
    base_url: str = ""
    api_key: str = ""
    models: list[AiModelInfo] = Field(default_factory=list)

    @field_validator("id", "label", "api_key", mode="before")
    @classmethod
    def _coerce_str(cls, value: object) -> str:
        '''Normalize junk ids/labels/keys to strings.'''
        return value if isinstance(value, str) else str(value or "")

    @field_validator("id")
    @classmethod
    def _ensure_id(cls, value: str) -> str:
        '''An empty id gets a fresh uuid so references stay resolvable.'''
        return value or uuid.uuid4().hex

    @field_validator("label")
    @classmethod
    def _ensure_label(cls, value: str) -> str:
        '''Empty labels fall back to a neutral name.'''
        return value.strip() or "Provider"

    @field_validator("protocol", mode="before")
    @classmethod
    def _normalize_protocol(cls, value: object) -> str:
        '''Unknown/missing protocols degrade to openai_compatible.'''
        if isinstance(value, str) and value in PROTOCOLS:
            return value
        return "openai_compatible"

    @field_validator("base_url", "api_key", mode="before")
    @classmethod
    def _strip(cls, value: object) -> str:
        '''Trim whitespace around URLs and keys.'''
        return value.strip() if isinstance(value, str) else ""

    @field_validator("models", mode="before")
    @classmethod
    def _drop_junk_models(cls, value: object) -> list:
        '''Keep dict entries with a non-empty model_id plus validated
        AiModelInfo instances (before-validators see both shapes).'''
        if not isinstance(value, list):
            return []
        cleaned: list[Any] = []
        for entry in value:
            if isinstance(entry, BaseModel):
                cleaned.append(entry)
            elif isinstance(entry, dict) and str(entry.get("model_id") or "").strip():
                cleaned.append(entry)
        return cleaned


class AiSettings(BaseModel):
    '''AI chat/agent preferences (``AppSettings.ai``).

    Attributes:
        chat_enabled: Whether the AI chat tab is shown in the main window
            (the View > AI chat toggle).
        providers: Configured provider endpoints.
        active_provider_id: Provider used for new turns (dangling ids are
            resolved to None at use time).
        active_model_id: Model used for new turns within the provider.
        temperature: Sampling temperature (0..2).
        reasoning_effort: Reasoning-effort choice for the active model
            (see ``llm.reasoning``; None = provider default).
    '''

    chat_enabled: bool = False
    providers: list[AiProvider] = Field(default_factory=list)
    active_provider_id: Optional[str] = None
    active_model_id: Optional[str] = None
    temperature: float = DEFAULT_TEMPERATURE
    reasoning_effort: Optional[str] = None

    @field_validator("chat_enabled", mode="before")
    @classmethod
    def _coerce_flag(cls, value: object) -> bool:
        '''Lenient bool coercion.'''
        return _coerce_bool(value)

    @field_validator("providers", mode="before")
    @classmethod
    def _drop_junk_providers(cls, value: object) -> list:
        '''Keep dict-shaped entries and validated AiProvider instances
        (before-validators see both shapes).'''
        if not isinstance(value, list):
            return []
        return [entry for entry in value if isinstance(entry, (dict, BaseModel))]

    @field_validator("temperature", mode="before")
    @classmethod
    def _clamp_temperature(cls, value: object) -> float:
        '''Junk/missing temperatures degrade to the default, out-of-range
        values are clamped into 0..MAX_TEMPERATURE.'''
        try:
            parsed = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return DEFAULT_TEMPERATURE
        if parsed != parsed:  # NaN
            return DEFAULT_TEMPERATURE
        return min(max(parsed, 0.0), MAX_TEMPERATURE)

    @field_validator(
        "active_provider_id", "active_model_id", "reasoning_effort", mode="before"
    )
    @classmethod
    def _optional_str(cls, value: object) -> Optional[str]:
        '''Empty/missing references become None.'''
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None
