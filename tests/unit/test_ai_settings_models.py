'''
File:   test_ai_settings_models.py
Brief:  Unit tests for the AI settings models and AppSettings integration.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import json
from pathlib import Path

import pytest

from brickgen.services import app_settings as asm
from brickgen.services.ai.settings_models import (
    DEFAULT_TEMPERATURE,
    PROTOCOLS,
    AiModelInfo,
    AiProvider,
    AiSettings,
    default_base_url,
)
from brickgen.services.app_settings import (
    AppSettings,
    load_app_settings,
    save_app_settings,
)


@pytest.fixture
def isolated_settings(monkeypatch, tmp_path: Path) -> Path:
    '''Redirect the settings file to a temp location.'''
    target = tmp_path / "settings.json"
    monkeypatch.setattr(asm, "app_settings_path", lambda: target)
    return target


def test_ai_defaults() -> None:
    '''Fresh settings carry an empty, disabled AI section.'''
    settings = AppSettings()
    assert settings.ai.chat_enabled is False
    assert settings.ai.providers == []
    assert settings.ai.active_provider_id is None
    assert settings.ai.temperature == DEFAULT_TEMPERATURE == 0.7


def test_ai_roundtrip(isolated_settings: Path) -> None:
    '''Providers, keys and limits survive a save/load cycle.'''
    settings = AppSettings(
        ai=AiSettings(
            chat_enabled=True,
            providers=[
                AiProvider(
                    label="OpenRouter",
                    base_url="https://openrouter.ai/api/v1",
                    api_key="sk-test",
                    models=[
                        {
                            "model_id": "gpt-4o",
                            "supports_tools": True,
                            "supports_vision": True,
                            "context_tokens": 128000,
                        }
                    ],
                )
            ],
            active_provider_id="abc",
            active_model_id="gpt-4o",
            temperature=1.5,
            reasoning_effort="high",
        )
    )
    save_app_settings(settings)
    loaded = load_app_settings()
    assert loaded == settings
    assert loaded.ai.providers[0].models[0].model_id == "gpt-4o"
    assert loaded.ai.providers[0].api_key == "sk-test"


def test_ai_lenient_protocol_and_temperature() -> None:
    '''Junk protocol/temperature values degrade instead of raising.'''
    settings = AiSettings(
        providers=[{"protocol": "bogus", "label": ""}],
        temperature=99.0,
    )
    provider = settings.providers[0]
    assert provider.protocol == "openai_compatible"
    assert provider.label == "Provider"
    assert settings.temperature == 2.0
    assert AiSettings(temperature="junk").temperature == DEFAULT_TEMPERATURE
    assert AiSettings(temperature=-3).temperature == 0.0


def test_ai_provider_id_and_models_leniency() -> None:
    '''Empty ids get uuids; junk model entries are dropped.'''
    provider = AiProvider(label="x", models=[{"nope": 1}, {"model_id": "m1"}, "junk"])
    assert provider.id
    assert [model.model_id for model in provider.models] == ["m1"]

    payload = provider.model_dump()
    payload["id"] = ""
    assert AiProvider(**payload).id


def test_ai_model_lenient_fields() -> None:
    '''Non-int token limits become None; flags coerce leniently.'''
    model = AiModelInfo(
        model_id="m",
        context_tokens="128000",
        max_output_tokens="junk",
        supports_tools="true",
        supports_vision="false",
        reasoning_support="levels",
    )
    assert model.context_tokens == 128000
    assert model.max_output_tokens is None
    assert model.supports_tools is True
    assert model.supports_vision is False
    assert model.reasoning_support == "levels"
    assert (
        AiModelInfo(model_id="m", reasoning_support="bogus").reasoning_support is None
    )


def test_ai_unknown_key_in_file_is_dropped(isolated_settings: Path) -> None:
    '''The unknown-key trim also works inside the ai section.'''
    save_app_settings(AppSettings())
    payload = json.loads(isolated_settings.read_text(encoding="utf-8"))
    payload["ai"]["legacy_field"] = 1
    isolated_settings.write_text(json.dumps(payload), encoding="utf-8")
    loaded = load_app_settings()
    assert loaded.ai == AiSettings()


def test_default_base_urls_cover_protocols() -> None:
    '''Every supported protocol has a documented default base URL.'''
    for protocol in PROTOCOLS:
        assert default_base_url(protocol).startswith("https://")
    assert default_base_url("bogus") == default_base_url("openai_compatible")
