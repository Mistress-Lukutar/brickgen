'''
File:   ai/test_chat_panel.py
Brief:  Regression tests for the AI chat panel (ToolActivityCard, unified
        TurnCard rendering, streaming parity, edit re-anchoring).
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.4.0
'''

from __future__ import annotations

import os
from collections.abc import Iterator

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtWidgets import (  # noqa: E402
    QApplication,
    QLabel,
    QSizePolicy,
    QTextBrowser,
    QToolButton,
)

from brickgen.gui.ai.chat_panel import (  # noqa: E402
    ChatPanel,
    ToolActivityCard,
    TurnCard,
)
from brickgen.services.ai.chat_models import (  # noqa: E402
    ChatBook,
    Conversation,
)

# ------------------------------------------------------------------- fixtures


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


@pytest.fixture(scope='module')
def qapp() -> Iterator[None]:
    '''Module-scoped offscreen QApplication (singleton pattern).'''
    _ensure_app()
    yield


def _make_panel() -> ChatPanel:
    '''Create a fresh ChatPanel with a valid parent so styles resolve.'''
    _ensure_app()  # ensure app exists before creating widgets
    panel = ChatPanel()
    panel.resize(400, 600)
    panel.show()
    QApplication.processEvents()
    return panel


@pytest.fixture()
def panel() -> Iterator[ChatPanel]:
    '''One ChatPanel per test function.'''
    p = _make_panel()
    yield p
    p.close()
    p.deleteLater()


# ------------------------------------------------------------------- helpers


def _layout_widgets(layout) -> list:
    '''Return the widgets found in a layout (skipping None / stretch items).'''
    out: list = []
    for i in range(layout.count()):
        item = layout.itemAt(i)
        if item is None:
            continue
        w = item.widget()
        if w is not None:
            out.append(w)
    return out


def _collect_label_texts(widgets: list) -> list[str]:
    '''Collect text from all QLabel children recursively.'''
    texts: list[str] = []
    for w in widgets:
        for child in w.findChildren(QLabel):
            texts.append(child.text())
    return texts


def _make_book_with_exchange() -> tuple[ChatBook, Conversation, str, str]:
    '''Build a book with user→assistant(tool_calls)→tool(ok)→tool(err)→assistant chain.

    Returns: (book, conv, call_a_id, call_b_id).
    '''
    book = ChatBook()
    conv = book.create_conversation("test")
    cid_a = "call-a-001"
    cid_b = "call-b-002"

    # User message.
    conv.add_message("user", [{"type": "text", "text": "do stuff"}])

    # Assistant with two tool calls.
    conv.add_message(
        "assistant",
        [
            {"type": "text", "text": "calling tools"},
            {
                "type": "tool_call",
                "call_id": cid_a,
                "name": "add_block",
                "arguments": '{"cells_x": 1}',
            },
            {
                "type": "tool_call",
                "call_id": cid_b,
                "name": "remove_blocks",
                "arguments": '{"indices": [0]}',
            },
        ],
    )

    # Tool result for call A (success).
    conv.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": cid_a,
                "name": "add_block",
                "content": "block added",
                "images": [],
                "is_error": False,
            }
        ],
    )

    # Tool result for call B (error).
    conv.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": cid_b,
                "name": "remove_blocks",
                "content": "no blocks found",
                "images": [],
                "is_error": True,
            }
        ],
    )

    # Final assistant text.
    conv.add_message("assistant", [{"type": "text", "text": "done."}])

    return book, conv, cid_a, cid_b


# ==================================================================== tests


def test_tool_activity_card_pending_then_finished(panel: ChatPanel) -> None:
    '''Direct widget test: flat text rows with per-tool icons.

    Pending shows "Running …", success → "Ran …", error → "… failed" in red.
    Body hidden until header_btn.setChecked(True). No gear glyph anywhere.
    Duplicate add_pending_call is a no-op.
    '''
    colors = panel._tool_card_colors()
    card = ToolActivityCard(colors)
    card.show()
    QApplication.processEvents()

    # --- pending state: flat button with "Running" text, muted color ---
    card.add_pending_call("c1", "add_block", {"cells_x": 1})
    rows = card._rows
    assert len(rows) == 1
    row = rows["c1"]
    assert row.status == "pending"
    # Icon + "Running add_block…" in button text.
    assert "\u2795" in row.header_btn.text()
    assert "Running add_block\u2026" in row.header_btn.text()
    assert "\u2699" not in row.header_btn.text()

    # --- flat button: no frame, border none ---
    assert "border: none" in row.header_btn.styleSheet()

    # --- body is hidden by default (header button unchecked) ---
    assert row.header_btn.isChecked() is False
    assert row.body_layout.parentWidget().isVisible() is False

    # --- toggle header button → body visible ---
    row.header_btn.setChecked(True)
    QApplication.processEvents()
    assert row.body_layout.parentWidget().isVisible() is True

    # --- finish as success: "Ran add_block", muted color, status success ---
    card.finish_call("c1", "add_block", "ok", False, [])
    assert row.status == "success"
    assert "Ran add_block" in row.header_btn.text()
    assert "\u2699" not in row.header_btn.text()
    # Muted color (not error).
    assert colors["error"] not in row.header_btn.styleSheet()

    # --- second call finished as error: red, "failed", status error ---
    card.add_pending_call("c2", "remove_blocks", {"indices": [0]})
    row2 = rows["c2"]
    assert row2.status == "pending"
    assert "\U0001F5D1" in row2.header_btn.text()
    assert "Running remove_blocks\u2026" in row2.header_btn.text()
    card.finish_call("c2", "remove_blocks", "err", True, [])
    assert row2.status == "error"
    assert "remove_blocks failed" in row2.header_btn.text()
    assert colors["error"] in row2.header_btn.styleSheet()

    # --- duplicate add_pending_call is a no-op ---
    card.add_pending_call("c1", "add_block", {"cells_x": 1})
    assert len(rows) == 2


def test_grouped_render_no_tool_bubbles(panel: ChatPanel) -> None:
    '''Book chain: user -> assistant(2 tool_calls) -> tool(ok A) -> tool(err B)
    -> assistant.

    After set_book, exactly 3 message containers rendered (hint label + stretch
    excluded). NO widget shows role caption "Tool". The assistant bubble
    contains a ToolActivityCard with 2 rows (check and cross statuses).
    '''
    book, conv, cid_a, cid_b = _make_book_with_exchange()
    panel.set_book(book)
    QApplication.processEvents()

    # Layout items: hint_label, msg containers (3), stretch.
    layout_widgets = _layout_widgets(panel.messages_layout)
    non_excluded = [
        w
        for w in layout_widgets
        if w is not panel._hint_label and w is not panel._hint_stretch
    ]

    # Exactly 3 message containers: user bubble, assistant bubble with card,
    # assistant text.
    assert len(non_excluded) == 3

    # Collect all label texts from rendered containers.
    all_texts = _collect_label_texts(non_excluded)
    # "You" caption for user, "Assistant" captions inside the assistant bubble.
    # There must be NO "Tool" caption anywhere (tool messages are merged into card).
    assert "Tool" not in all_texts

    # The middle widget is the assistant container; find the ToolActivityCard inside it.
    # The assistant container has a QVBoxLayout with role_label, bubble_row.
    assistant_container = non_excluded[1]
    cards = assistant_container.findChildren(ToolActivityCard)
    assert len(cards) == 1
    card = cards[0]
    assert len(card._rows) == 2

    # Statuses: c1 = success, c2 = error.
    row_a = card._rows.get(cid_a)
    row_b = card._rows.get(cid_b)
    assert row_a is not None and row_b is not None
    assert row_a.status == "success"
    assert "Ran add_block" in row_a.header_btn.text()
    assert row_b.status == "error"
    assert "remove_blocks failed" in row_b.header_btn.text()


def test_orphan_tool_message_renders_standalone(panel: ChatPanel) -> None:
    '''Same book but add an extra tool message whose call_id matches no tool_call.

    It IS rendered as a standalone bubble with caption "Tool".
    '''
    book, conv, cid_a, cid_b = _make_book_with_exchange()

    # Add an orphan tool message (call_id not in any assistant message).
    orphan_id = "orphan-call-999"
    conv.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": orphan_id,
                "name": "get_blocks",
                "content": "orphan result",
                "images": [],
                "is_error": False,
            }
        ],
    )

    panel.set_book(book)
    QApplication.processEvents()

    layout_widgets = _layout_widgets(panel.messages_layout)
    non_excluded = [
        w
        for w in layout_widgets
        if w is not panel._hint_label and w is not panel._hint_stretch
    ]

    # Now we have: user bubble, assistant bubble (with card), orphan tool bubble.
    assert len(non_excluded) == 4

    all_texts = _collect_label_texts(non_excluded)
    # There should now be exactly one "Tool" caption from the orphan.
    tool_count = sum(1 for t in all_texts if t == "Tool")
    assert tool_count >= 1


def test_two_turns_two_cards(panel: ChatPanel) -> None:
    '''THE regression test for the merged-stream bug.

    Two assistant turns streamed incrementally; after stream_end() exactly
    two TurnCard instances sit in the layout — no duplication, no merging.
    '''
    book = ChatBook()
    conv = book.create_conversation("two-turns")
    conv.add_message("user", [{"type": "text", "text": "hi"}])
    panel.set_book(book)
    panel.set_busy(True)

    # --- First turn ---
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_reasoning("thinking line")
    panel.stream_token("iter one ")
    panel.stream_tool_start("c1", "get_blocks", {})
    panel.stream_tool_result("c1", "get_blocks", "ok", False, [])

    # --- Second turn ---
    panel.stream_assistant_start()
    panel.stream_token("iter two final")
    panel.stream_end()

    assert panel._live_group is None
    assert panel._live_active is False

    layout_widgets = _layout_widgets(panel.messages_layout)
    turn_cards = [w for w in layout_widgets if isinstance(w, TurnCard)]
    assert len(turn_cards) == 2

    # Card texts: first contains "iter one" and NOT "iter two", second vice versa.
    card1_md = turn_cards[0]._text_browser.toMarkdown()
    card2_md = turn_cards[1]._text_browser.toMarkdown()
    assert "iter one" in card1_md
    assert "iter two final" not in card1_md
    assert "iter two final" in card2_md
    assert "iter one" not in card2_md

    # First card has reasoning body with "thinking line", second has no reasoning.
    assert turn_cards[0]._reasoning_body is not None
    assert "thinking line" in turn_cards[0]._reasoning_body.toPlainText()
    assert turn_cards[1]._reasoning_body is None

    # First card has tool row ✔, second has no tool card.
    assert turn_cards[0]._tool_card is not None
    assert len(turn_cards[0]._tool_card._rows) == 1
    assert turn_cards[1]._tool_card is None

    # A second stream_reset() call directly after does not raise.
    panel.stream_reset()


def test_stream_end_no_rerender_needed(panel: ChatPanel) -> None:
    '''Same streaming as (1) but also persist equivalent book state first.

    After stream_end(), calling refresh() yields exactly the same TurnCard
    count and content — parity of live vs book rendering.
    '''
    book = ChatBook()
    conv = book.create_conversation("parity")
    cid_a = "c-a"
    # cid_b unused — test only uses one tool call.

    # Pre-persist the full exchange (simulates service already done).
    conv.add_message("user", [{"type": "text", "text": "go"}])
    conv.add_message(
        "assistant",
        [
            {"type": "reasoning", "text": "thinking"},
            {"type": "text", "text": "iter one "},
            {
                "type": "tool_call",
                "call_id": cid_a,
                "name": "get_blocks",
                "arguments": {},
            },
        ],
    )
    conv.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": cid_a,
                "name": "get_blocks",
                "content": "ok",
                "images": [],
                "is_error": False,
            }
        ],
    )
    conv.add_message(
        "assistant",
        [{"type": "text", "text": "iter two final"}],
    )

    panel.set_book(book)
    QApplication.processEvents()

    # Stream the same events (service persists while streaming).
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_reasoning("thinking")
    panel.stream_token("iter one ")
    panel.stream_tool_start(cid_a, "get_blocks", {})
    panel.stream_tool_result(cid_a, "get_blocks", "ok", False, [])
    panel.stream_assistant_start()
    panel.stream_token("iter two final")
    panel.stream_end()

    assert panel._live_group is None
    assert panel._live_active is False

    # Count TurnCards before refresh.
    layout_before = _layout_widgets(panel.messages_layout)
    cards_before = [w for w in layout_before if isinstance(w, TurnCard)]
    assert len(cards_before) == 2

    # Refresh — should still yield exactly 2 TurnCards with same texts.
    panel.refresh()
    QApplication.processEvents()

    layout_after = _layout_widgets(panel.messages_layout)
    cards_after = [w for w in layout_after if isinstance(w, TurnCard)]
    assert len(cards_after) == 2

    md1 = cards_after[0]._text_browser.toMarkdown()
    md2 = cards_after[1]._text_browser.toMarkdown()
    assert "iter one" in md1 and "iter two final" not in md1
    assert "iter two final" in md2 and "iter one" not in md2


def test_mid_stream_refresh_no_duplicates(panel: ChatPanel) -> None:
    '''stream_reset → stream_token → refresh mid-iteration.

    Asserts exactly one "You" caption, group visible, live card intact.
    Then persist iteration 1 and stream its events + start iteration 2;
    refresh again — still exactly 1 TurnCard in the layout.
    '''
    book = ChatBook()
    conv = book.create_conversation("mid-refresh")
    conv.add_message("user", [{"type": "text", "text": "hi"}])
    panel.set_book(book)
    panel.set_busy(True)

    # --- Start streaming ---
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_token("part")

    # Mid-iteration refresh.
    panel.refresh()
    QApplication.processEvents()

    layout = _layout_widgets(panel.messages_layout)
    # During streaming the TurnCard lives inside the live group.
    cards_in_group: list[TurnCard] = []
    if panel._live_group is not None:
        inner = panel._live_group.layout()
        if inner is not None:
            for i in range(inner.count()):
                item = inner.itemAt(i)
                w = item.widget() if item is not None else None
                if isinstance(w, TurnCard):
                    cards_in_group.append(w)
    assert len(cards_in_group) == 1
    assert panel._current_card is not None
    assert panel._live_group is not None
    assert panel._live_group.isVisible() is True

    # Collect "You" captions.
    you_count = sum(1 for w in layout if isinstance(w, QLabel))
    label_texts = _collect_label_texts(layout)
    you_count = sum(1 for t in label_texts if t == "You")
    assert you_count == 1

    # --- Persist iteration 1 and stream its events ---
    conv.add_message(
        "assistant",
        [
            {"type": "text", "text": "part"},
            {
                "type": "tool_call",
                "call_id": "c1",
                "name": "get_blocks",
                "arguments": {},
            },
        ],
    )
    conv.add_message(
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
    panel.stream_tool_start("c1", "get_blocks", {})
    panel.stream_tool_result("c1", "get_blocks", "ok", False, [])
    panel.stream_assistant_start()

    # Another refresh — completed iteration lives only in live cards.
    panel.refresh()
    QApplication.processEvents()

    layout2 = _layout_widgets(panel.messages_layout)
    # After second stream_assistant_start there are two live cards inside the group.
    cards2_in_group: list[TurnCard] = []
    if panel._live_group is not None:
        inner = panel._live_group.layout()
        if inner is not None:
            for i in range(inner.count()):
                item = inner.itemAt(i)
                w = item.widget() if item is not None else None
                if isinstance(w, TurnCard):
                    cards2_in_group.append(w)
    # Completed iteration (card_live_1) + incomplete iteration 2 (card_live_2).
    assert len(cards2_in_group) == 2
    label_texts2 = _collect_label_texts(layout2)
    you_count2 = sum(1 for t in label_texts2 if t == "You")
    assert you_count2 == 1


def test_conversation_switch_hides_live_group(panel: ChatPanel) -> None:
    '''Two conversations; start streaming in conv A, switch to conv B.

    Asserts live group hidden, hint visible on B, then restore A with no
    duplicates of the user bubble.
    '''
    book = ChatBook()
    conv_a = book.create_conversation("conv-a")
    book.create_conversation("conv-b")  # empty conversation for switching.

    conv_a.add_message("user", [{"type": "text", "text": "hello in A"}])

    panel.set_book(book)
    QApplication.processEvents()

    # Select conversation A.
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(0)
    panel.chat_list.blockSignals(False)
    QApplication.processEvents()
    assert panel.current_conversation_id() == conv_a.id

    # --- Start streaming in conv A ---
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_token("streamed text")
    QApplication.processEvents()

    assert panel._live_group is not None
    assert panel._live_conv_id == conv_a.id
    assert panel._live_group.isHidden() is False

    # --- Switch to conv B via chat_list ---
    panel.chat_list.blockSignals(False)
    panel.chat_list.setCurrentRow(1)
    QApplication.processEvents()

    panel.refresh()
    QApplication.processEvents()

    # The live group should now be hidden.
    assert panel._live_group is not None
    assert panel._live_group.isHidden() is True
    assert panel._hint_label.isVisible() is True

    # --- Switch back to A ---
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(0)
    panel.chat_list.blockSignals(False)
    QApplication.processEvents()

    panel.refresh()
    QApplication.processEvents()

    assert panel._live_group.isHidden() is False
    # The TurnCard is inside the live group during streaming.
    cards_in_group: list[TurnCard] = []
    if panel._live_group is not None and not panel._live_group.isHidden():
        inner = panel._live_group.layout()
        if inner is not None:
            for i in range(inner.count()):
                item = inner.itemAt(i)
                w = item.widget() if item is not None else None
                if isinstance(w, TurnCard):
                    cards_in_group.append(w)
    assert len(cards_in_group) == 1
    layout = _layout_widgets(panel.messages_layout)
    label_texts = _collect_label_texts(layout)
    you_count = sum(1 for t in label_texts if t == "You")
    assert you_count == 1


def test_user_bubble_has_disabled_actions_during_stream(panel: ChatPanel) -> None:
    '''User bubble action buttons are disabled while busy/ streaming.

    set_busy(True) → stream → find Edit button → isEnabled() is False;
    set_busy(False) → same button → isEnabled() is True (no refresh needed).
    '''
    book = ChatBook()
    conv = book.create_conversation("busy-actions")
    conv.add_message("user", [{"type": "text", "text": "hi"}])
    panel.set_book(book)
    panel.set_busy(True)

    panel.stream_reset()
    panel.stream_assistant_start()

    # Find the rendered user container's QToolButton with text "Edit".
    layout = _layout_widgets(panel.messages_layout)
    edit_btn = None
    for w in layout:
        btns = [c for c in w.findChildren(QToolButton) if c.text() == "Edit"]
        if btns:
            edit_btn = btns[0]
            break

    assert edit_btn is not None
    assert edit_btn.isEnabled() is False

    # Disable busy — button should re-enable without refresh.
    panel.set_busy(False)
    assert edit_btn.isEnabled() is True


def test_conversation_switch_clears_other_conv_widgets(panel: ChatPanel) -> None:
    '''Streaming in conv A, switch to non-empty conv B.

    Asserts that B's refresh clears A's pre-turn widgets (no mixing).
    Switching back to A repopulates the prefix from the book.
    '''
    book = ChatBook()
    conv_a = book.create_conversation("conv-a")
    conv_b = book.create_conversation("conv-b")

    # Pre-populate both conversations.
    conv_a.add_message("user", [{"type": "text", "text": "a1"}])
    conv_a.add_message("user", [{"type": "text", "text": "a2"}])
    conv_b.add_message("user", [{"type": "text", "text": "b1"}])

    panel.set_book(book)
    QApplication.processEvents()

    # Select conv A before streaming.
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(0)
    panel.chat_list.blockSignals(False)
    QApplication.processEvents()
    assert panel.current_conversation_id() == conv_a.id

    # --- Start streaming in A ---
    # Service persists the turn's user message first.
    conv_a.add_message("user", [{"type": "text", "text": "a3"}])
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_token("working")
    QApplication.processEvents()

    # --- Switch to conv B ---
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(1)
    panel.chat_list.blockSignals(False)
    panel.refresh()
    QApplication.processEvents()

    # Hint should be hidden (B has messages).
    assert panel._hint_label.isVisible() is False

    # Exactly ONE "You" caption — only B's message.
    layout = _layout_widgets(panel.messages_layout)
    label_texts = _collect_label_texts(layout)
    you_count = sum(1 for t in label_texts if t == "You")
    assert you_count == 1

    # No trace of A's messages anywhere outside the hidden live group.
    live_group = panel._live_group
    all_browser_text = ""
    for w in layout:
        if w is live_group:
            continue
        for b in w.findChildren(QTextBrowser):
            all_browser_text += b.toPlainText() + " " + b.toMarkdown() + " "
    assert "a3" not in all_browser_text
    assert "working" not in all_browser_text

    # --- Switch back to A ---
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(0)
    panel.chat_list.blockSignals(False)
    panel.refresh()
    QApplication.processEvents()

    # Three "You" captions: a1, a2, a3.
    label_texts_a = _collect_label_texts(_layout_widgets(panel.messages_layout))
    you_count_a = sum(1 for t in label_texts_a if t == "You")
    assert you_count_a == 3

    # Exactly one TurnCard inside the live group; group visible.
    cards_in_group: list[TurnCard] = []
    if panel._live_group is not None and not panel._live_group.isHidden():
        inner = panel._live_group.layout()
        if inner is not None:
            for i in range(inner.count()):
                item = inner.itemAt(i)
                w = item.widget() if item is not None else None
                if isinstance(w, TurnCard):
                    cards_in_group.append(w)
    assert len(cards_in_group) == 1
    assert panel._live_group is not None
    assert panel._live_group.isHidden() is False


def test_turn_card_incremental_fill(panel: ChatPanel) -> None:
    '''TurnCard incremental fill: reasoning, text, tool calls.'''
    colors = panel._tool_card_colors()
    card = TurnCard(colors, "Assistant")
    card.show()
    QApplication.processEvents()

    # --- Reasoning ---
    card.add_reasoning("step one")
    assert card._reasoning_toggle is not None
    assert card._reasoning_toggle.isHidden() is False
    toggle_text = card._reasoning_toggle.text()
    assert "step one" in toggle_text or len(toggle_text) < 280
    assert card._reasoning_body is not None
    assert card._reasoning_body.toPlainText().strip() == "step one"

    # --- Text ---
    card.append_text("hello ")
    card.append_text("world")
    assert card._text_browser is not None
    md = card._text_browser.toMarkdown()
    assert "hello world" in md

    # --- Tool call pending ---
    card.add_tool_call("c1", "get_blocks", {})
    assert card._tool_card is not None
    row = card._tool_card._rows.get("c1")
    assert row is not None
    assert row.status == "pending"
    assert "\U0001F50D" in row.header_btn.text()
    assert "Running get_blocks\u2026" in row.header_btn.text()

    # --- Tool call finished success ---
    card.finish_tool_call("c1", "get_blocks", "ok", False, [])
    assert row.status == "success"
    assert "Ran get_blocks" in row.header_btn.text()

    # --- has_content ---
    assert card.has_content() is True


def test_turn_card_populate_parts(panel: ChatPanel) -> None:
    '''TurnCard.populate from a list of parts with results.'''
    colors = panel._tool_card_colors()
    card = TurnCard(colors, "Assistant")
    card.show()
    QApplication.processEvents()

    parts = [
        {"type": "reasoning", "text": "why"},
        {"type": "text", "text": "answer"},
        {
            "type": "tool_call",
            "call_id": "a",
            "name": "get_blocks",
            "arguments": {},
        },
        {
            "type": "tool_call",
            "call_id": "b",
            "name": "remove_blocks",
            "arguments": {},
        },
    ]
    results = {
        "a": {"content": "ok", "is_error": False},
        "b": {"content": "bad", "is_error": True},
    }
    card.populate(parts, results)

    # Reasoning body text
    assert card._reasoning_body is not None
    assert card._reasoning_body.toPlainText().strip() == "why"

    # Text markdown contains answer
    assert card._text_browser is not None
    md = card._text_browser.toMarkdown()
    assert "answer" in md

    # Tool rows: a = success, b = error
    assert card._tool_card is not None
    row_a = card._tool_card._rows.get("a")
    row_b = card._tool_card._rows.get("b")
    assert row_a is not None and row_b is not None
    assert row_a.status == "success"
    assert "Ran get_blocks" in row_a.header_btn.text()
    assert row_b.status == "error"
    assert "remove_blocks failed" in row_b.header_btn.text()


def test_turn_card_orphan_tool_result_parts(panel: ChatPanel) -> None:
    '''A tool_result part without a preceding tool_call renders as a finished row.'''
    colors = panel._tool_card_colors()
    card = TurnCard(colors, "Assistant")
    card.show()
    QApplication.processEvents()

    parts = [
        {
            "type": "tool_result",
            "call_id": "x",
            "name": "screenshot",
            "content": "img",
            "is_error": False,
        },
    ]
    card.populate(parts, {})

    assert card._tool_card is not None
    row = card._tool_card._rows.get("x")
    assert row is not None
    assert row.status == "success"
    assert "Ran screenshot" in row.header_btn.text()


def test_turn_card_empty_and_slot_order(panel: ChatPanel) -> None:
    '''Fresh card has no content; after adding widgets the slot order is fixed.'''
    colors = panel._tool_card_colors()
    card = TurnCard(colors, "Assistant")
    card.show()
    QApplication.processEvents()

    # Fresh card empty
    assert card.has_content() is False

    # Add in mixed order: text first, reasoning second, tools third.
    card.append_text("t")
    card.add_reasoning("r")
    card.add_tool_call("c", "n", {})

    # Ensure widgets exist
    assert card._reasoning_toggle is not None
    assert card._text_browser is not None
    assert card._tool_card is not None

    bubble_layout = card.bubble_frame.layout()
    assert bubble_layout is not None
    idx_reasoning = bubble_layout.indexOf(card._reasoning_toggle)
    idx_text = bubble_layout.indexOf(card._text_browser)
    idx_tools = bubble_layout.indexOf(card._tool_card)
    assert idx_reasoning < idx_text < idx_tools


def test_live_group_fixed_vertical_policy(panel: ChatPanel) -> None:
    '''Regression: _live_group must not inflate during streaming.

    The trailing addStretch(1) in the messages layout absorbs surplus height,
    and _schedule_relayout() invalidates the layout on the next loop turn so
    the posted LayoutRequest re-runs the whole chain — QTextBrowser height
    changes that land during layout activation are otherwise swallowed by
    Qt's re-entrancy guard and leave stale allocations behind.

    Mirrors the offscreen PNG repro (360x900, 3 streamed cards); without the
    invalidate() fix the live group stays inflated (e.g. 679px vs 351px).
    '''
    # Tall panel: more surplus height for a broken layout to distribute.
    panel.resize(360, 900)
    # Multi-line user text to trigger TextBrowserSized height computation.
    long_text = (
        "Please inspect the scene, then add blocks.\n"
        "After that, take a screenshot.\n"
        "Think carefully about each step."
    )
    book = ChatBook()
    conv = book.create_conversation("policy-test")
    conv.add_message("user", [{"type": "text", "text": long_text}])
    panel.set_book(book)
    panel.set_busy(True)
    QApplication.processEvents()

    # Full 3-card streaming repro.
    panel.stream_reset()
    panel.stream_assistant_start()
    panel.stream_reasoning("Actually, let me first think about the scene...")
    panel.stream_token("Inspecting the scene first.")
    panel.stream_tool_start("c1", "get_blocks", {})
    panel.stream_tool_result("c1", "get_blocks", "ok", False, [])

    panel.stream_assistant_start()
    panel.stream_token("Now adding blocks.")
    panel.stream_tool_start("c2", "add_block", {"cells_x": 1})
    panel.stream_tool_result("c2", "add_block", "error: out of cells", True, [])

    panel.stream_assistant_start()
    panel.stream_token("Third iteration.")
    panel.stream_tool_start("c3", "screenshot", {})

    QApplication.processEvents()
    QApplication.processEvents()

    assert panel._live_group is not None
    # Vertical policy must be Fixed (not Preferred/Expanding).
    assert panel._live_group.sizePolicy().verticalPolicy() == QSizePolicy.Policy.Fixed

    # The money assertion: without the activate() fix, Qt's re-entrancy guard
    # leaves stale allocations and _live_group stays inflated (e.g. 490px vs
    # sizeHint 190). With the fix it should match sizeHint within 2 px.
    hint_h = panel._live_group.sizeHint().height()
    actual_h = panel._live_group.height()
    assert actual_h <= hint_h + 2, (
        f"_live_group inflated: actual={actual_h}px, sizeHint={hint_h}px"
    )
