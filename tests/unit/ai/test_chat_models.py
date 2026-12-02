'''
File:   test_chat_models.py
Brief:  Unit tests for the chat tree models and container serialization.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

from brickgen.services.ai.chat_models import (
    CHAT_SCHEMA_NAME,
    ChatBook,
    Conversation,
    from_container,
    to_container,
)


def test_add_message_chains_to_active_leaf() -> None:
    '''Messages auto-parent onto the active leaf, forming a chain.'''
    conversation = Conversation()
    first = conversation.add_message("user", [{"type": "text", "text": "Hi"}])
    second = conversation.add_message("assistant", [{"type": "text", "text": "Hello!"}])
    assert second.parent_id == first.id
    assert conversation.active_leaf_id == second.id
    assert [m.id for m in conversation.active_messages()] == [first.id, second.id]
    # First user text becomes the title.
    assert conversation.title == "Hi"


def test_edit_creates_sibling_version() -> None:
    '''An edit branches off the original's parent (a sibling version).'''
    conversation = Conversation()
    root = conversation.add_message("user", [{"type": "text", "text": "v1"}])
    reply = conversation.add_message("assistant", [{"type": "text", "text": "a"}])
    edited = conversation.add_message(
        "user",
        [{"type": "text", "text": "v2"}],
        root.parent_id,
    )
    assert edited.parent_id == root.parent_id
    assert conversation.active_leaf_id == edited.id
    # Versions share the parent.
    assert conversation.user_versions(edited) == [root, edited]
    # The old branch is still in the tree.
    assert conversation.active_messages() == [edited]
    conversation.set_active_leaf(reply.id)
    assert conversation.active_messages() == [root, reply]


def test_deepest_leaf_and_branch_switch() -> None:
    '''Selecting an ancestor follows the newest continuation.'''
    conversation = Conversation()
    root = conversation.add_message("user", [{"type": "text", "text": "q"}])
    a1 = conversation.add_message("assistant", [{"type": "text", "text": "1"}])
    conversation.set_active_leaf(root.id)
    a2 = conversation.add_message("assistant", [{"type": "text", "text": "2"}])
    # Still on the a2 branch: deepest leaf follows the newest child.
    conversation.set_active_leaf(root.id)
    assert conversation.deepest_leaf().id == a2.id
    conversation.set_active_leaf(a1.id)
    assert conversation.deepest_leaf().id == a1.id
    assert [m.id for m in conversation.active_messages()] == [root.id, a1.id]


def test_container_roundtrip() -> None:
    '''to_container / from_container preserve the full tree.'''
    book = ChatBook()
    conversation = book.create_conversation()
    conversation.add_message("user", [{"type": "text", "text": "Hi"}])
    conversation.add_message(
        "assistant",
        [
            {"type": "text", "text": "On it."},
            {
                "type": "tool_call",
                "call_id": "c1",
                "name": "get_blocks",
                "arguments": "{}",
            },
        ],
    )
    conversation.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": "c1",
                "name": "get_blocks",
                "content": "ok",
                "images": [],
                "is_error": False,
            }
        ],
    )
    restored = from_container(to_container(book))
    assert restored == book
    payload = to_container(book)
    assert payload["schema"]["name"] == CHAT_SCHEMA_NAME
    assert payload["schema"]["version"] == 1


def test_from_container_lenient() -> None:
    '''Junk payloads and foreign schemas yield an empty book.'''
    assert from_container(None).conversations == []
    assert from_container([]).conversations == []
    assert (
        from_container({"schema": {"name": "other", "version": 9}}).conversations == []
    )
    book = from_container(
        {
            "schema": {"name": CHAT_SCHEMA_NAME, "version": 1},
            "conversations": [
                {"title": "x", "messages": [{"role": "bogus", "parts": ["junk"]}]}
            ],
        }
    )
    assert len(book.conversations) == 1
    assert book.conversations[0].messages[0].role == "user"
    assert book.conversations[0].messages[0].parts == []


def test_delete_conversation() -> None:
    '''Deleting removes exactly the one conversation.'''
    book = ChatBook()
    first = book.create_conversation()
    second = book.create_conversation()
    assert book.delete_conversation(first.id) is True
    assert [c.id for c in book.conversations] == [second.id]
    assert book.delete_conversation("nope") is False
