'''
File:   ai/test_chat_panel.py
Brief:  Regression tests for the AI chat panel (ToolActivityCard, message
        rendering dedup, streaming parity, edit re-anchoring).
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os
from collections.abc import Iterator

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel  # noqa: E402

from brickgen.gui.ai.chat_panel import (  # noqa: E402
    ChatPanel,
    ToolActivityCard,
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
    '''Direct widget test: add_pending_call shows "…", finish_call sets ✔ or ✘.

    The result body widget is NOT visible before toggling the header button,
    visible after header_btn.setChecked(True).
    '''
    colors = panel._tool_card_colors()
    card = ToolActivityCard(colors)
    card.show()
    QApplication.processEvents()

    # --- pending state shows "…" (muted ellipsis) ---
    card.add_pending_call("c1", "add_block", {"cells_x": 1})
    rows = card._rows
    assert len(rows) == 1
    row = rows["c1"]
    assert row.status_label.text() == "\u2026"
    assert row.status == "pending"

    # --- finish as success → ✔ (green) ---
    card.finish_call("c1", "add_block", "ok", False, [])
    assert row.status_label.text() == "\u2714"
    assert row.status == "success"

    # --- body is hidden by default (header button unchecked) ---
    assert row.header_btn.isChecked() is False
    # Visibility flag set by arrow_btn.toggled -> setVisible.
    assert row.body_layout.parentWidget().isVisible() is False

    # --- toggle header button → body visible ---
    row.header_btn.setChecked(True)
    QApplication.processEvents()
    assert row.body_layout.parentWidget().isVisible() is True

    # --- second call finished as error → ✘ (red) ---
    card.add_pending_call("c2", "remove_blocks", {"indices": [0]})
    row2 = rows["c2"]
    assert row2.status_label.text() == "\u2026"
    card.finish_call("c2", "remove_blocks", "err", True, [])
    assert row2.status_label.text() == "\u2718"
    assert row2.status == "error"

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

    # Statuses: c1 = ✔, c2 = ✘.
    row_a = card._rows.get(cid_a)
    row_b = card._rows.get(cid_b)
    assert row_a is not None and row_b is not None
    assert row_a.status_label.text() == "\u2714"
    assert row_b.status_label.text() == "\u2718"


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


def test_refresh_mid_stream_keeps_live_and_skips_echo(panel: ChatPanel) -> None:
    '''stream_reset("hi") + conv.add_message(user, "hi") + stream_token("hel").

    Asserts:
    - _live_widget still has a parent (not destroyed).
    - Layout order: hint_label, prior_msg_container(s), _live_widget, stretch.
    - The new "hi" user message is NOT rendered as a separate bubble.
    '''
    book = ChatBook()
    conv = book.create_conversation("mid-stream")

    # Add one prior user message to the conversation (simulates service persisting it).
    conv.add_message("user", [{"type": "text", "text": "hi"}])

    panel.set_book(book)
    QApplication.processEvents()

    layout_before = _layout_widgets(panel.messages_layout)
    non_excluded_before = [
        w
        for w in layout_before
        if w is not panel._hint_label and w is not panel._hint_stretch
    ]
    assert len(non_excluded_before) == 1  # just the prior user bubble

    # --- Start streaming ---
    panel.stream_reset("hi")
    QApplication.processEvents()

    # _pending_first_refresh should be True.
    assert panel._pending_first_refresh is True

    # _live_widget must exist and have a parent in the layout.
    assert panel._live_widget is not None
    live_parent = panel._live_widget.parent()
    assert live_parent is not None  # has a parent (not destroyed)

    # --- Simulate service persisting user message via conv.add_message ---
    conv.add_message("user", [{"type": "text", "text": "hi"}])

    # --- stream_token fires the pending-first-refresh ---
    panel.stream_token("hel")
    QApplication.processEvents()

    # _pending_first_refresh should now be False.
    assert panel._pending_first_refresh is False

    # _live_widget must STILL have a parent (no RuntimeError on next call).
    assert panel._live_widget is not None
    assert panel._live_widget.parent() is not None

    # Verify layout order: hint_label, prior_msg_container(s), _live_widget, stretch.
    layout_after = _layout_widgets(panel.messages_layout)
    live_idx = None
    for i, w in enumerate(layout_after):
        if w is panel._live_widget:
            live_idx = i
            break
    assert live_idx is not None

    # Everything before live_idx should be the prior user bubble.
    items_before_live = [
        w
        for w in layout_after[:live_idx]
        if w is not panel._hint_label and w is not panel._hint_stretch
    ]
    assert len(items_before_live) == 1  # just the prior message container

    # The new "hi" echo is NOT rendered as a separate bubble — the live widget
    # represents it.
    all_texts = _collect_label_texts(layout_after)
    # There should be exactly one "You" caption (from the prior message), not two.
    you_count = sum(1 for t in all_texts if t == "You")
    assert you_count == 1

    # A subsequent stream_token("lo") must work without RuntimeError.
    panel.stream_token("lo")
    QApplication.processEvents()
    assert panel._live_widget is not None
    assert panel._live_widget.parent() is not None


def test_stream_end_clears_live_state(panel: ChatPanel) -> None:
    '''After streaming (start/tool_start/tool_result) then stream_end():

    _live_widget, _live_tools_card, _live_text_browser, _live_echo_text,
    _live_conv_id, _pending_first_refresh are all None/False; a following
    refresh() renders the final merged card.
    '''
    book = ChatBook()
    conv = book.create_conversation("stream-end")

    # Build a mini exchange: user → assistant(1 tool_call) → tool result.
    cid = "c-done"
    conv.add_message("user", [{"type": "text", "text": "go"}])
    conv.add_message(
        "assistant",
        [
            {
                "type": "tool_call",
                "call_id": cid,
                "name": "add_block",
                "arguments": "{}",
            },
        ],
    )
    conv.add_message(
        "tool",
        [
            {
                "type": "tool_result",
                "call_id": cid,
                "name": "add_block",
                "content": "done",
                "images": [],
                "is_error": False,
            }
        ],
    )

    panel.set_book(book)
    QApplication.processEvents()

    # --- Stream a tool call ---
    panel.stream_reset("go")
    panel.stream_tool_start(cid, "add_block", {})
    panel.stream_tool_result(cid, "add_block", "done", False, [])
    QApplication.processEvents()

    # State is live.
    assert panel._live_widget is not None
    assert panel._live_tools_card is not None
    assert panel._live_text_browser is not None
    assert panel._live_echo_text == "go"
    assert panel._live_conv_id is not None
    # stream_tool_start clears _pending_first_refresh (it triggers the first refresh).
    assert panel._pending_first_refresh is False

    # --- End streaming ---
    panel.stream_end()
    QApplication.processEvents()

    # All live state cleared.
    assert panel._live_widget is None
    assert panel._live_tools_card is None
    assert panel._live_text_browser is None
    assert panel._live_echo_text is None
    assert panel._live_conv_id is None
    assert panel._pending_first_refresh is False

    # A following refresh() renders the final merged card (no standalone tool bubble).
    panel.refresh()
    QApplication.processEvents()

    layout_widgets = _layout_widgets(panel.messages_layout)
    non_excluded = [
        w
        for w in layout_widgets
        if w is not panel._hint_label and w is not panel._hint_stretch
    ]
    # Should have user bubble + assistant bubble (with ToolActivityCard).
    assert len(non_excluded) == 2

    # Find the assistant container's ToolActivityCard.
    assistant_container = non_excluded[1]
    cards = assistant_container.findChildren(ToolActivityCard)
    assert len(cards) == 1
    card = cards[0]
    assert len(card._rows) == 1
    assert card._rows[cid].status_label.text() == "\u2714"


def test_live_stream_content_visible(panel: ChatPanel) -> None:
    '''During streaming the assistant bubble content must be VISIBLE.

    Regression: the live bubble frame was built but never added to the
    assistant container layout, so tokens and tool rows were invisible
    until the turn finished (content appeared only via the end-of-turn
    refresh).
    '''
    book = ChatBook()
    conv = book.create_conversation('live-visible')
    conv.add_message('user', [{'type': 'text', 'text': 'prior'}])
    panel.set_book(book)
    QApplication.processEvents()

    panel.stream_reset('new question')
    panel.stream_token('streamed answer')
    panel.stream_tool_start('c-vis', 'add_block', {})
    panel.stream_tool_result('c-vis', 'add_block', 'ok', False, [])
    QApplication.processEvents()

    assert panel._live_widget is not None
    assert panel._live_text_browser is not None
    assert panel._live_tools_card is not None
    # The bubble content itself must be on screen (a parented, shown chain).
    assert panel._live_text_browser.isVisible() is True
    assert panel._live_tools_card.isVisible() is True
    # The tool row exists and is visible.
    row = panel._live_tools_card._rows['c-vis']
    assert row.status_label.isVisible() is True
    assert row.status_label.text() == '\u2714'


def test_live_widget_hidden_on_conversation_switch(panel: ChatPanel) -> None:
    '''Two conversations; start streaming in conv A, switch to conv B, refresh.

    Asserts _live_widget.isHidden() is True and conv B's state shows the hint label.
    '''
    book = ChatBook()
    conv_a = book.create_conversation("conv-a")
    book.create_conversation("conv-b")

    # Add a message to A so it has content.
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
    panel.stream_reset("hello in A")
    QApplication.processEvents()

    assert panel._live_widget is not None
    assert panel._live_conv_id == conv_a.id
    assert panel._live_widget.isHidden() is False

    # --- Switch to conv B via chat_list (emit signal path) ---
    panel.chat_list.blockSignals(False)  # ensure signals unblocked
    panel.chat_list.setCurrentRow(1)
    QApplication.processEvents()

    # Refresh triggers the conversation mismatch check.
    panel.refresh()
    QApplication.processEvents()

    # The live widget should now be hidden (it belongs to conv A, not B).
    assert panel._live_widget is not None
    assert panel._live_widget.isHidden() is True

    # Conv B's state shows the hint label (empty conversation).
    assert panel._hint_label.isVisible() is True
