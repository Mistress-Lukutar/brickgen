'''
File:   chat_models.py
Brief:  Project-bound chat history: conversation/message tree models.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.0.0

Messages form a tree (``parent_id``); ``active_leaf_id`` marks the branch
tip that is displayed and extended.  Versions of one user message are its
siblings (same ``parent_id``).  Persisted inside the .bgp container as the
``chats.json`` entry (see ``project_io``).

Lenient on purpose: junk parts/roles degrade instead of raising so one bad
message cannot invalidate the whole project file.
'''

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from typing import Any, Optional

from pydantic import BaseModel, Field, field_validator

CHAT_SCHEMA_NAME = "brickgen-chats"
CHAT_SCHEMA_VERSION = 1

ROLES = ("user", "assistant", "tool")
_AUTO = object()  # sentinel: auto-parent to the active leaf


def _now_iso() -> str:
    '''Return the current UTC time as an ISO-8601 string.'''
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class ChatMessage(BaseModel):
    '''One message in the conversation tree.

    ``parts`` is the synth-style JSON part list: ``{"type": "text", ...}``,
    ``{"type": "tool_call", "call_id", "name", "arguments"}`` or
    ``{"type": "tool_result", "call_id", "name", "content", "images",
    "is_error"}``.  Part dicts are kept verbatim (no per-part models) — the
    renderer and the LLM-turn builder interpret them.
    '''

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    parent_id: Optional[str] = None
    role: str = "user"
    parts: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("id", "parent_id", mode="before")
    @classmethod
    def _coerce_id(cls, value: object) -> Optional[str]:
        '''Junk ids become None (root) — the factory default covers new ids.'''
        if isinstance(value, str) and value.strip():
            return value.strip()
        return None

    @field_validator("id")
    @classmethod
    def _ensure_id(cls, value: Optional[str]) -> str:
        '''A message always has a usable id.'''
        return value or uuid.uuid4().hex

    @field_validator("role", mode="before")
    @classmethod
    def _coerce_role(cls, value: object) -> str:
        '''Unknown roles degrade to "user".'''
        return value if value in ROLES else "user"

    @field_validator("parts", mode="before")
    @classmethod
    def _coerce_parts(cls, value: object) -> list:
        '''Keep only dict-shaped parts.'''
        if not isinstance(value, list):
            return []
        return [part for part in value if isinstance(part, dict)]


class Conversation(BaseModel):
    '''One chat: a message tree plus the active branch tip.'''

    id: str = Field(default_factory=lambda: uuid.uuid4().hex)
    title: str = "New chat"
    created_at: str = Field(default_factory=_now_iso)
    updated_at: str = Field(default_factory=_now_iso)
    active_leaf_id: Optional[str] = None
    messages: list[ChatMessage] = Field(default_factory=list)

    @field_validator("id", "title", mode="before")
    @classmethod
    def _coerce_str(cls, value: object) -> str:
        '''Normalize junk ids/titles to strings.'''
        return value if isinstance(value, str) else str(value or "")

    @field_validator("id")
    @classmethod
    def _ensure_id(cls, value: str) -> str:
        '''An empty id gets a fresh uuid.'''
        return value or uuid.uuid4().hex

    @field_validator("title")
    @classmethod
    def _ensure_title(cls, value: str) -> str:
        '''Empty titles fall back to a neutral name.'''
        return value.strip() or "New chat"

    # ------------------------------------------------------------- tree ops

    def message(self, message_id: Optional[str]) -> Optional[ChatMessage]:
        '''Return a message by id (None when absent).'''
        if not message_id:
            return None
        return next((m for m in self.messages if m.id == message_id), None)

    def _children_map(self) -> dict[Optional[str], list[ChatMessage]]:
        '''Group messages by parent id (None = branch roots).'''
        result: dict[Optional[str], list[ChatMessage]] = {}
        for message in self.messages:
            result.setdefault(message.parent_id, []).append(message)
        return result

    def deepest_leaf(self) -> Optional[ChatMessage]:
        '''Follow the newest child from the active leaf to a tip.

        Used when switching branches: a user picks an ancestor and the
        view follows the latest continuation of that branch.
        '''
        children = self._children_map()
        current = self.message(self.active_leaf_id)
        if current is None:
            return None
        while True:
            kids = children.get(current.id)
            if not kids:
                return current
            current = kids[-1]

    def active_messages(self) -> list[ChatMessage]:
        '''Return the messages of the active branch, oldest first.'''
        leaf = self.deepest_leaf()
        chain: list[ChatMessage] = []
        seen: set[str] = set()
        while leaf is not None and leaf.id not in seen:
            seen.add(leaf.id)
            chain.append(leaf)
            leaf = self.message(leaf.parent_id)
        chain.reverse()
        return chain

    def add_message(
        self,
        role: str,
        parts: list[dict[str, Any]],
        parent_id: Any = _AUTO,
    ) -> ChatMessage:
        '''Append a message to the tree and make it the active leaf.

        Args:
            role: "user" | "assistant" | "tool".
            parts: JSON part dicts (kept verbatim).
            parent_id: Explicit parent (edit/retry branches off the
                original's parent), or the ``_AUTO`` sentinel to chain onto
                the current active leaf.

        Returns:
            The created message.
        '''
        if parent_id is _AUTO:
            parent_id = self.active_leaf_id
        message = ChatMessage(role=role, parts=parts, parent_id=parent_id)
        self.messages.append(message)
        self.active_leaf_id = message.id
        self.updated_at = _now_iso()
        if role == "user" and self.title == "New chat":
            first_text = next(
                (part.get("text", "") for part in parts if part.get("type") == "text"),
                "",
            )
            if first_text.strip():
                self.title = first_text.strip()[:60]
        return message

    def user_versions(self, message: ChatMessage) -> list[ChatMessage]:
        '''Return all user messages sharing ``message``'s parent, oldest
        first (the version group shown as ‹ k/n › chips).'''
        if message.role != "user":
            return []
        siblings = [
            m
            for m in self.messages
            if m.role == "user" and m.parent_id == message.parent_id
        ]
        return siblings

    def set_active_leaf(self, message_id: str) -> bool:
        '''Switch the displayed branch to contain ``message_id``.

        The leaf follows the newest continuation from that message.

        Returns:
            True when the message exists and the leaf was changed.
        '''
        target = self.message(message_id)
        if target is None:
            return False
        self.active_leaf_id = target.id
        self.updated_at = _now_iso()
        return True


class ChatBook(BaseModel):
    '''All conversations of a project (project-bound chat history).'''

    conversations: list[Conversation] = Field(default_factory=list)

    @field_validator("conversations", mode="before")
    @classmethod
    def _drop_junk(cls, value: object) -> list:
        '''Keep dict-shaped and validated conversation entries.'''
        if not isinstance(value, list):
            return []
        return [entry for entry in value if isinstance(entry, (dict, BaseModel))]

    # --------------------------------------------------------------- lookup

    def conversation(self, conversation_id: Optional[str]) -> Optional[Conversation]:
        '''Return a conversation by id (None when absent).'''
        if not conversation_id:
            return None
        return next((c for c in self.conversations if c.id == conversation_id), None)

    def create_conversation(self, title: str = "New chat") -> Conversation:
        '''Append and return a fresh conversation.'''
        conversation = Conversation(title=title)
        self.conversations.append(conversation)
        return conversation

    def delete_conversation(self, conversation_id: str) -> bool:
        '''Remove a conversation; True when it existed.'''
        before = len(self.conversations)
        self.conversations = [c for c in self.conversations if c.id != conversation_id]
        return len(self.conversations) < before


def to_container(book: ChatBook) -> dict:
    '''Serialize a ChatBook into the ``chats.json`` payload.'''
    return {
        "schema": {"name": CHAT_SCHEMA_NAME, "version": CHAT_SCHEMA_VERSION},
        "conversations": [
            conversation.model_dump() for conversation in book.conversations
        ],
    }


def from_container(payload: object) -> ChatBook:
    '''Parse a ``chats.json`` payload, tolerating junk.

    Containers with a foreign schema (future versions) yield an empty book
    instead of failing the whole project load.

    Args:
        payload: Raw parsed ``chats.json`` dict (or anything else).

    Returns:
        A ChatBook, possibly empty.
    '''
    if not isinstance(payload, dict):
        return ChatBook()
    schema = payload.get("schema")
    if isinstance(schema, dict) and (
        schema.get("name") != CHAT_SCHEMA_NAME
        or schema.get("version") != CHAT_SCHEMA_VERSION
    ):
        return ChatBook()
    try:
        return ChatBook.model_validate(
            {"conversations": payload.get("conversations") or []}
        )
    except Exception:  # noqa: BLE001 - chats must never break project load
        return ChatBook()
