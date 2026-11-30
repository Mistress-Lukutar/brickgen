'''
File:   test_project_chats.py
Brief:  Unit tests for the chats.json entry inside .bgp containers.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

from pathlib import Path

import pytest

from brickgen.core.project import Project
from brickgen.services.ai.chat_models import ChatBook, from_container, to_container
from brickgen.services.project_io import (
    load_chats,
    load_project,
    save_project,
)


@pytest.fixture
def path(tmp_path: Path) -> Path:
    '''Destination .bgp path inside a temp directory.'''
    return tmp_path / "project.bgp"


def test_container_without_chats_entry(path: Path) -> None:
    '''A plain save/load cycle has no chats entry and loads None.'''
    save_project(Project(), path)
    assert load_chats(path) is None
    assert load_project(path) is not None  # the project itself loads fine


def test_chats_roundtrip(path: Path) -> None:
    '''Saved chats load back through from_container.'''
    book = ChatBook()
    conversation = book.create_conversation(title="Session")
    conversation.add_message("user", [{"type": "text", "text": "Hi"}])
    save_project(Project(), path, chats=to_container(book))

    payload = load_chats(path)
    assert payload is not None
    restored = from_container(payload)
    assert restored == book


def test_chats_preserved_on_none(path: Path) -> None:
    '''A later save with chats=None keeps the existing entry verbatim.'''
    book = ChatBook()
    book.create_conversation(title="Keep me")
    save_project(Project(), path, chats=to_container(book))
    save_project(Project(), path)  # scene-only save
    restored = from_container(load_chats(path))
    assert [c.title for c in restored.conversations] == ["Keep me"]


def test_chats_replaced_by_new_payload(path: Path) -> None:
    '''Passing a fresh payload overwrites the stored one.'''
    first = ChatBook()
    first.create_conversation(title="one")
    second = ChatBook()
    second.create_conversation(title="two")
    save_project(Project(), path, chats=to_container(first))
    save_project(Project(), path, chats=to_container(second))
    restored = from_container(load_chats(path))
    assert [c.title for c in restored.conversations] == ["two"]


def test_legacy_plain_json_has_no_chats(tmp_path: Path) -> None:
    '''Legacy plain-JSON files simply report no chats.'''
    legacy = tmp_path / "old.json"
    legacy.write_text("{}", encoding="utf-8")
    assert load_chats(legacy) is None
