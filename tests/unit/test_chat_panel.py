'''
File:   test_chat_panel.py
Brief:  Offscreen GUI tests for the AI chat panel integration through MainWindow.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Any

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtCore import QEvent, Qt  # noqa: E402
from PySide6.QtGui import QKeyEvent  # noqa: E402
from PySide6.QtWidgets import QApplication, QToolButton  # noqa: E402

from brickgen.gui.app import MainWindow  # noqa: E402
from brickgen.services.ai.agent import service as agent_service_module  # noqa: E402
from brickgen.services.ai.agent.service import TurnParams  # noqa: E402
from brickgen.services.ai.llm.types import (  # noqa: E402
    AiProtocol,
    Endpoint,
    StopReason,
    TextDelta,
    ToolCall,
    ToolCallsReady,
    TurnComplete,
)

# ------------------------------------------------------------------- fixtures


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


def _pump_until(window: MainWindow, condition, timeout_s: float = 30.0) -> bool:
    '''Pump Qt events until the condition holds (queued signals).'''
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


class FakeClient:
    '''Scripted LLM client (one event list per stream_chat call).'''

    def __init__(self, scripts: list[list[object]]) -> None:
        self.scripts = list(scripts)
        self.requests: list = []

    async def stream_chat(self, request):
        self.requests.append(request)
        for event in self.scripts.pop(0):
            yield event

    async def fetch_models(self, base_url, api_key):
        return []


def _params() -> TurnParams:
    return TurnParams(
        endpoint=Endpoint(
            'https://api.example.com/v1', 'k', 'm1', AiProtocol.OPENAI_COMPATIBLE
        )
    )


@pytest.fixture(scope='module')
def window() -> Iterator[MainWindow]:
    '''One MainWindow for the whole module (worker spawns are expensive).'''
    _ensure_app()
    win = MainWindow()
    win.resize(1200, 760)
    win.show()
    # Wait until initial generation has landed so the window is stable.
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if (
            not win._jobs.busy_count()
            and not win._regen_timer.isActive()
            and not win._scene_dirty
        ):
            break
        time.sleep(0.05)
    yield win
    win._dirty = False
    win._agent_engine.shutdown()
    win._jobs.close()
    win.close()


# ==================================================================== tests


def test_view_checkbox_toggles_chat_tab(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    '''The View > AI chat checkbox toggles sidebar-tab visibility
    and persists settings.'''
    monkeypatch.setattr('brickgen.gui.app.save_app_settings', lambda s: None)

    original = window._app_settings.ai.chat_enabled

    try:
        # --- Enable the chat tab ---
        window._act_ai_chat.setChecked(True)
        assert window._app_settings.ai.chat_enabled is True
        assert window._sidebar_tabs.isTabVisible(1) is True
        assert window._sidebar_tabs.tabBar().isVisibleTo(window._sidebar_tabs) is True

        # --- Disable the chat tab ---
        window._act_ai_chat.setChecked(False)
        assert window._app_settings.ai.chat_enabled is False
        assert window._sidebar_tabs.isTabVisible(1) is False
        assert not window._sidebar_tabs.tabBar().isVisibleTo(window._sidebar_tabs)
    finally:
        # Restore original state so subsequent tests see the expected baseline.
        window._app_settings.ai.chat_enabled = original
        window._act_ai_chat.setChecked(original)


def test_fake_engine_streams_into_panel(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    '''A full turn streams token events through the panel and persists
    assistant text.'''
    fake = FakeClient(
        [
            [
                TextDelta('\u041f\u0440\u0438\u0432\u0435\u0442'),
                TurnComplete(StopReason.END_TURN, 3, 5),
            ]
        ]
    )
    monkeypatch.setattr(agent_service_module, 'get_llm_client', lambda protocol: fake)
    monkeypatch.setattr(window, '_agent_turn_params', lambda: _params())

    # Ensure a conversation exists.
    if window._chat_panel.current_conversation_id() is None:
        window._on_chat_created()

    # Determinism: clear messages so the widget count starts from zero.
    cid = window._chat_panel.current_conversation_id()
    conv = window._chats.conversation(cid)
    conv.messages.clear()
    conv.active_leaf_id = None
    window._chat_panel.refresh()

    before_count = window._chat_panel.messages_layout.count()

    # Hook into events.
    _events: list[tuple[str, dict]] = []
    window._agent_engine.event_received.connect(
        lambda name, payload: _events.append((name, payload))
    )

    window._on_chat_send(
        '\u0421\u043a\u0430\u0436\u0438 \u043f\u0440\u0438\u0432\u0435\u0442'
    )  # noqa: E501

    # Pump until the engine has produced events (proves the coroutine ran).
    assert _pump_until(window, lambda: bool(_events))
    # Then wait for turn_done to arrive.
    assert _pump_until(window, lambda: 'turn_done' in [n for n, _ in _events])
    # Finally wait for busy to clear (engine finished the turn).
    assert _pump_until(window, lambda: not window._agent_engine.busy)

    # Events contain token then turn_done.
    names = [name for name, _ in _events]
    assert 'token' in names
    assert 'turn_done' in names
    assert names.index('token') < names.index('turn_done')

    # The conversation has an assistant message with the streamed text.
    active = conv.active_messages()
    assistant_msgs = [m for m in active if m.role == 'assistant']
    assert len(assistant_msgs) >= 1
    text_parts = [
        p.get('text', '')
        for m in assistant_msgs
        for p in m.parts
        if p.get('type') == 'text'
    ]
    full_text = ''.join(text_parts)
    assert '\u041f\u0440\u0438\u0432\u0435\u0442' in full_text

    # Panel rendered message widgets (at least the hint + user + assistant).
    after_count = window._chat_panel.messages_layout.count()
    assert after_count >= before_count

    # Busy off -> send button says "Send" again.
    assert window._chat_panel.btn_send.text() == 'Send'

    # Clean up edit state for the module fixture.
    window._chat_panel.cancel_edit()


def test_confirm_banner_remove_blocks(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    '''A denied tool confirmation hides the banner and keeps all blocks.'''
    block_count_before = len(window._project.blocks)

    # Create a fresh conversation so we start clean.
    window._on_chat_created()
    # set_book tries to keep the previous combo selection; force it to the
    # newest conversation (last item) so our messages land in the right place.
    panel = window._chat_panel
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(panel.chat_list.count() - 1)
    panel.chat_list.blockSignals(False)
    cid_new = panel.current_conversation_id()
    assert cid_new is not None, "expected a conversation after _on_chat_created"
    conv_new = window._chats.conversation(cid_new)
    assert conv_new is not None
    conv_new.messages.clear()
    conv_new.active_leaf_id = None

    fake = FakeClient(
        [
            [ToolCallsReady([ToolCall('cd1', 'remove_blocks', '{"indices": [0]}')])],
            [TurnComplete(StopReason.END_TURN, 1, 1)],
        ]
    )
    monkeypatch.setattr(agent_service_module, 'get_llm_client', lambda protocol: fake)
    monkeypatch.setattr(window, '_agent_turn_params', lambda: _params())

    # Track events for debugging.
    _ev3: list[tuple[str, dict]] = []
    window._agent_engine.event_received.connect(
        lambda name, payload: _ev3.append((name, payload))
    )

    window._on_chat_send('\u0443\u0434\u0430\u043b\u0438 \u0431\u043b\u043e\u043a')  # noqa: E501

    # Wait for the tool_confirm banner to appear.
    panel = window._chat_panel
    assert _pump_until(window, lambda: not panel.banner.isHidden())
    assert 'remove_blocks' in window._chat_panel.banner_text.text()

    # Click DENY.  Wait for the resumed turn's synthetic error result
    # (queued event) — a bare busy check can pass before the worker even
    # starts the resume coroutine.
    window._chat_panel.banner_deny.click()
    assert _pump_until(window, lambda: 'tool_result' in [n for n, _ in _ev3])
    assert _pump_until(window, lambda: not window._agent_engine.busy)

    # The conversation has a tool message with is_error=True part.
    cid = window._chat_panel.current_conversation_id()
    conv = window._chats.conversation(cid)
    active = conv.active_messages()
    _all_roles = [m.role for m in conv.messages]
    assert len(conv.messages) >= 3, (
        f"expected >=3 msgs in conv '{conv.title}', "
        f"got {len(conv.messages)} roles={_all_roles} events={[n for n, _ in _ev3]}"
    )
    tool_msgs = [m for m in active if m.role == 'tool']
    assert len(tool_msgs) >= 1, f"no tool messages in active chain, roles={_all_roles}"
    error_parts = [
        p
        for m in tool_msgs
        for p in m.parts
        if p.get('type') == 'tool_result' and p.get('is_error') is True
    ]
    assert len(error_parts) >= 1

    # Blocks unchanged (denied).
    block_count_after = len(window._project.blocks)
    assert block_count_after == block_count_before

    # Panel back to Send.
    assert window._chat_panel.btn_send.text() == 'Send'


def test_chats_round_trip_through_bgp(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch, tmp_path: pytest.TempPath
) -> None:
    '''Chat messages survive a .bgp save and load round-trip.'''
    # Ensure a conversation exists.
    if window._chat_panel.current_conversation_id() is None:
        window._on_chat_created()

    cid = window._chat_panel.current_conversation_id()
    conv = window._chats.conversation(cid)

    # Add a user message directly.
    conv.add_message('user', [{'type': 'text', 'text': 'round trip'}])

    original_path = window._project_path

    try:
        path = tmp_path / 'chats_test.bgp'
        assert window._write_project(path) is True

        from brickgen.services.ai.chat_models import from_container  # noqa: E402
        from brickgen.services.project_io import load_chats  # noqa: E402

        payload = load_chats(path)
        assert payload is not None
        schema = payload.get('schema', {})
        assert schema.get('name') == 'brickgen-chats'

        book = from_container(payload)
        found_text = False
        for c in book.conversations:
            for m in c.messages:
                if m.role == 'user':
                    for p in m.parts:
                        if p.get('type') == 'text':
                            if 'round trip' in p.get('text', ''):
                                found_text = True
        assert found_text, 'round-trip message not found in loaded chats'

        window._dirty = False
    finally:
        window._project_path = original_path


def test_history_drawer_toggle(window: MainWindow) -> None:
    '''btn_history toggles history_drawer visibility.'''
    panel = window._chat_panel
    # Use isHidden (widget-level flag) since the chat tab may not be active.
    assert panel.history_drawer.isHidden() is True
    panel.btn_history.click()
    assert panel.history_drawer.isHidden() is False
    panel.btn_history.click()
    assert panel.history_drawer.isHidden() is True


def test_chat_list_delete_emits_conversation_deleted(
    window: MainWindow, monkeypatch: pytest.MonkeyPatch
) -> None:
    '''Clicking the "x" button on a history row emits conversation_deleted.'''
    # Ensure we have at least one conversation.
    if window._chat_panel.current_conversation_id() is None:
        window._on_chat_created()

    panel = window._chat_panel
    # Create a second conversation to test deletion.
    window._on_chat_created()

    # Force selection to the second (newest) conversation.
    panel.chat_list.blockSignals(True)
    panel.chat_list.setCurrentRow(panel.chat_list.count() - 1)
    panel.chat_list.blockSignals(False)
    cid_to_delete = panel.current_conversation_id()
    assert cid_to_delete is not None

    # Track the signal.
    deleted_ids: list[str] = []
    panel.conversation_deleted.connect(deleted_ids.append)

    # Find the row for this conversation and click its delete button.
    found = False
    for i in range(panel.chat_list.count()):
        item = panel.chat_list.item(i)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == cid_to_delete:
            widget = panel.chat_list.itemWidget(item)
            if widget is not None:
                for child in widget.findChildren(QToolButton):
                    if child.text() == "\u2715":
                        child.click()
                        found = True
                        break
        if found:
            break

    assert found, "delete button not found"
    QApplication.processEvents()
    time.sleep(0.1)
    assert cid_to_delete in deleted_ids


def test_conversation_switch_via_chat_list(window: MainWindow) -> None:
    '''Switching conversations via chat_list emits conversation_switched.'''
    panel = window._chat_panel

    # Ensure at least two conversations exist.
    if panel.chat_list.count() < 2:
        window._on_chat_created()
    if panel.chat_list.count() < 2:
        window._on_chat_created()

    assert panel.chat_list.count() >= 2

    switched_ids: list[str] = []
    panel.conversation_switched.connect(switched_ids.append)

    # Switch to the second conversation (don't block signals so the signal fires).
    # Go to row 0 first since set_book may have selected the last row.
    panel.chat_list.setCurrentRow(0)
    QApplication.processEvents()
    panel.chat_list.setCurrentRow(1)

    QApplication.processEvents()
    time.sleep(0.1)
    assert len(switched_ids) >= 1
    # The current_conversation_id should now reflect the second conversation.
    new_cid = panel.current_conversation_id()
    assert new_cid is not None


def _press(panel: Any, key: object, shift: bool = False) -> None:
    if shift:
        mods = Qt.KeyboardModifier.ShiftModifier
    else:
        mods = Qt.KeyboardModifier.NoModifier
    event = QKeyEvent(QEvent.Type.KeyPress, key, mods)
    panel._composer_key_event(event)  # type: ignore[arg-type]


def test_enter_sends_and_shift_enter_newlines(
    window: MainWindow,
) -> None:
    '''Enter (no Shift) emits send_requested; Shift+Enter inserts a newline.'''
    panel = window._chat_panel
    sent: list[str] = []
    panel.send_requested.connect(sent.append)
    panel.composer.setPlainText('hello')
    _press(panel, Qt.Key.Key_Return)
    assert sent == ['hello']
    assert panel.composer.toPlainText() == ''

    _press(panel, Qt.Key.Key_A)  # typing a letter never sends
    _press(panel, Qt.Key.Key_Return, shift=True)
    assert sent == ['hello']
    assert panel.composer.toPlainText() == '\n'


def test_composer_grows_with_content(window: MainWindow) -> None:
    '''Multi-line text grows the composer; clearing shrinks it back.'''
    panel = window._chat_panel
    # In the fontless offscreen env doc_h ≈ lines px; need enough lines to
    # push doc_h + 14 above the 44 px minimum (i.e. > 30 lines).
    panel.composer.setFixedHeight(44)
    base = panel.composer.height()
    panel.composer.setPlainText('\n'.join(f'line{i}' for i in range(50)))
    QApplication.processEvents()
    grown = panel.composer.height()
    assert grown > base
    panel.composer.setPlainText('')
    QApplication.processEvents()
    assert panel.composer.height() == 44


def test_esc_cancels_edit(window: MainWindow) -> None:
    '''Esc with an active edit target calls cancel_edit.'''
    from PySide6.QtCore import Qt as QtCoreQt  # noqa: E402

    panel = window._chat_panel
    assert panel._edit_target_id is None
    panel.begin_edit('msg-1')
    assert panel._edit_target_id == 'msg-1'

    event = QKeyEvent(
        QEvent.Type.KeyPress,
        QtCoreQt.Key.Key_Escape,
        QtCoreQt.KeyboardModifier.NoModifier,
    )
    panel._composer_key_event(event)  # type: ignore[arg-type]
    assert panel._edit_target_id is None
