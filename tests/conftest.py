'''
File:   conftest.py
Brief:  Shared pytest fixtures for BrickGen tests.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

from pathlib import Path

import pytest

from brickgen.core.models import BlockSettings
from brickgen.services import app_settings as asm


@pytest.fixture(autouse=True)
def _isolated_app_settings(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    '''Redirect app-settings persistence away from the user's real file.

    GUI tests open and save projects; that path saves app settings, and
    without this fixture every test run clobbers the real
    ``Documents/BrickGen/settings.json`` (user preferences "mysteriously"
    reset after running the suite).
    '''
    monkeypatch.setattr(
        asm, 'app_settings_path', lambda: tmp_path / 'settings.json'
    )


@pytest.fixture
def default_settings() -> BlockSettings:
    '''Factory defaults matching the specification (1x1 block).'''
    return BlockSettings()


@pytest.fixture
def settings_2x6() -> BlockSettings:
    '''A 2x6 form example.'''
    return BlockSettings(cells_x=2, cells_y=6)
