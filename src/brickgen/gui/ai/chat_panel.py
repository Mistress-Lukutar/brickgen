'''
File:   chat_panel.py
Brief:  AI chat sidebar panel: conversation list, message rendering, composer,
        streaming, and tool-confirmation banner.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0

Talks to the rest of the app only through Qt signals (outgoing) and
slots/methods (incoming). Does NOT import MainWindow, ChatEngine, or
AgentBridge.
'''

from __future__ import annotations

import base64
import html
import json
import logging
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QScrollArea,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from brickgen.services.ai.chat_models import ChatBook, ChatMessage, Conversation

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ signals


class ChatPanel(QWidget):
    '''AI chat sidebar panel with conversation list, message rendering,
    composer, streaming area, and tool-confirmation banner.

    Signals:
        send_requested(str):         Composer text (normal send).
        stop_requested():            Send button pressed while busy.
        edit_requested(str, str):    (message_id, new_text) — edited resend.
        retry_requested(str):        (message_id) — resend unchanged.
        version_selected(str):       (message_id) — user picked a sibling.
        conversation_switched(str):  (conversation_id) — combo changed by user.
        conversation_created():      "+" button.
        conversation_deleted(str):   (conversation_id) — delete button.
        confirm_resolved(str, bool, bool): (request_id, approved, always_allow).
    '''

    send_requested = Signal(str)
    stop_requested = Signal()
    edit_requested = Signal(str, str)
    retry_requested = Signal(str)
    version_selected = Signal(str)
    conversation_switched = Signal(str)
    conversation_created = Signal()
    conversation_deleted = Signal(str)
    confirm_resolved = Signal(str, bool, bool)

    # --------------------------------------------------------------- __init__

    def __init__(self, parent: QWidget | None = None) -> None:
        '''Create the chat panel with all sub-widgets.'''
        super().__init__(parent)
        self._book: Optional[ChatBook] = None
        self._busy = False
        self._edit_target_id: Optional[str] = None
        self._image_cache: dict[str, list[bytes]] = {}
        self._stream_text = ""
        self._live_widget: Optional[QWidget] = None
        self._live_reasoning_label: Optional[QLabel] = None
        self._live_tools_layout: Optional[QVBoxLayout] = None
        self._live_browser: Optional[TextBrowserSized] = None
        self._busy_sensitive: list[QWidget] = []
        self._confirm_request_id: Optional[str] = None

        self.setMinimumWidth(300)
        self._build_ui()

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        '''Build the complete widget tree.'''
        layout = QVBoxLayout(self)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(8)

        # --- Conversation toolbar ---
        conv_hbox = QHBoxLayout()
        conv_hbox.setSpacing(4)

        self.combo_conversations = QComboBox()
        self.combo_conversations.setMinimumWidth(120)
        self.combo_conversations.currentIndexChanged.connect(self._on_combo_changed)
        conv_hbox.addWidget(self.combo_conversations)

        self.btn_new_chat = QToolButton()
        self.btn_new_chat.setText("+ New")
        self.btn_new_chat.setToolTip("Create a new conversation")
        self.btn_new_chat.clicked.connect(self.conversation_created.emit)
        conv_hbox.addWidget(self.btn_new_chat)

        self.btn_delete_chat = QToolButton()
        self.btn_delete_chat.setText("Delete")
        self.btn_delete_chat.setToolTip("Delete the current conversation")
        self.btn_delete_chat.clicked.connect(self._on_delete_clicked)
        conv_hbox.addWidget(self.btn_delete_chat)

        layout.addLayout(conv_hbox)

        # --- Messages area ---
        self.messages_area = QScrollArea()
        self.messages_area.setFrameShape(QFrame.Shape.NoFrame)
        self.messages_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.messages_area.setWidgetResizable(True)

        msg_container = QWidget()
        self.messages_layout = QVBoxLayout(msg_container)
        self.messages_layout.setContentsMargins(4, 4, 4, 4)
        self.messages_layout.setSpacing(8)
        self.messages_layout.addStretch(1)

        # Empty hint (shown when no conversations or no active messages)
        self._hint_label = QLabel("No conversations yet")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setStyleSheet("color: #999; font-style: italic;")
        self._hint_label.setVisible(False)
        self.messages_layout.insertWidget(0, self._hint_label)

        self.messages_area.setWidget(msg_container)
        layout.addWidget(self.messages_area)

        # --- Error strip (red inline banner above composer) ---
        self.error_strip = QLabel()
        self.error_strip.setVisible(False)
        self.error_strip.setStyleSheet(
            "background: #fdd; color: #a00; padding: 4px; "
            "border-radius: 3px; font-size: 11pt;"
        )
        layout.addWidget(self.error_strip)

        # --- Composer area ---
        composer_hbox = QHBoxLayout()
        composer_hbox.setSpacing(4)

        self.composer = QPlainTextEdit()
        self.composer.setPlaceholderText("Ask the agent\u2026  (Ctrl+Enter)")
        self.composer.setMaximumHeight(100)
        self.composer.setMinimumHeight(80)
        self.composer.setStyleSheet(
            "QPlainTextEdit { padding: 4px; background: #fafafa; "
            "border: 1px solid #ccc; border-radius: 4px; }"
        )
        self.composer.keyPressEvent = self._composer_key_event  # type: ignore[method-assign]
        composer_hbox.addWidget(self.composer)

        self.btn_send = QPushButton("Send")
        self.btn_send.setFixedWidth(70)
        self.btn_send.clicked.connect(self._on_send_clicked)
        composer_hbox.addWidget(self.btn_send)

        layout.addLayout(composer_hbox)

        # --- Edit cue ---
        self.edit_cue = QLabel("\u270e\u200b Editing message \u2014 Esc to cancel")
        self.edit_cue.setStyleSheet("color: #888; font-style: italic; padding: 2px;")
        self.edit_cue.setVisible(False)
        self.edit_cue.mousePressEvent = lambda _: self.cancel_edit()  # type: ignore[assignment]
        layout.addWidget(self.edit_cue)

        # --- Confirm banner ---
        self.banner = QFrame()
        self.banner.setVisible(False)
        self.banner.setStyleSheet(
            "QFrame { background: #f0f4ff; border: 1px solid #99b; "
            "border-radius: 4px; padding: 6px; }"
        )
        banner_layout = QVBoxLayout(self.banner)

        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setStyleSheet("font-size: 12pt;")
        banner_layout.addWidget(self.banner_text)

        self.banner_always = QCheckBox("Always allow this tool this session")
        banner_layout.addWidget(self.banner_always)

        btn_row = QHBoxLayout()
        self.banner_approve = QPushButton("Approve")
        self.banner_approve.clicked.connect(self._on_banner_approve)
        btn_row.addWidget(self.banner_approve)

        self.banner_deny = QPushButton("Deny")
        self.banner_deny.clicked.connect(self._on_banner_deny)
        btn_row.addWidget(self.banner_deny)

        banner_layout.addLayout(btn_row)
        layout.addWidget(self.banner)

        layout.addStretch(1)

    # --------------------------------------------------------- composer events

    def _composer_key_event(self, event: Any) -> None:
        '''Ctrl+Enter sends; plain Enter inserts newline; Esc cancels edit.'''
        from PySide6.QtCore import Qt as QtCoreQt
        from PySide6.QtGui import QKeyEvent

        if isinstance(event, QKeyEvent):
            if (
                event.modifiers() & QtCoreQt.KeyboardModifier.ControlModifier
                and event.key() == QtCoreQt.Key.Key_Return
            ):
                self._on_send_clicked()
                return
            if event.key() == QtCoreQt.Key.Key_Escape and self._edit_target_id:
                self.cancel_edit()
                return

        # Fall through to normal key handling (newline on Enter)
        QPlainTextEdit.keyPressEvent(self.composer, event)  # type: ignore[arg-type]

    def _on_send_clicked(self) -> None:
        '''Handle send / stop button clicks.'''
        if self._busy:
            self.stop_requested.emit()
            return

        text = self.composer.toPlainText().strip()

        if self._edit_target_id:
            self.edit_requested.emit(self._edit_target_id, text)
            self.cancel_edit()
            self.composer.setPlainText("")
            return

        if text:
            self.send_requested.emit(text)
            self.composer.setPlainText("")
            self.error_strip.setVisible(False)

    def _on_combo_changed(self, index: int) -> None:
        '''Combo changed by user: emit conversation_switched.'''
        cid = self.combo_conversations.itemData(index)
        if cid is not None:
            self.conversation_switched.emit(str(cid))

    def _on_delete_clicked(self) -> None:
        cid = self.current_conversation_id()
        if cid:
            self.conversation_deleted.emit(cid)

    # ------------------------------------------------------- confirm banner

    def _on_banner_approve(self) -> None:
        rid = self._confirm_request_id
        if rid is not None:
            self.confirm_resolved.emit(rid, True, self.banner_always.isChecked())
            self.clear_confirm()

    def _on_banner_deny(self) -> None:
        rid = self._confirm_request_id
        if rid is not None:
            self.confirm_resolved.emit(rid, False, False)
            self.clear_confirm()

    # --------------------------------------------------------- public API

    def set_book(self, book: ChatBook) -> None:
        '''Bind a new ChatBook and do a full rebuild (combo + messages).'''
        self._book = book
        old_id = self.current_conversation_id()
        self.combo_conversations.blockSignals(True)
        self.combo_conversations.clear()
        for conv in book.conversations:
            self.combo_conversations.addItem(conv.title, userData=conv.id)

        # Try to keep selection by previous id; else last; else nothing.
        selected = False
        if old_id:
            for i in range(self.combo_conversations.count()):
                if self.combo_conversations.itemData(i) == old_id:
                    self.combo_conversations.setCurrentIndex(i)
                    selected = True
                    break
        if not selected and self.combo_conversations.count() > 0:
            self.combo_conversations.setCurrentIndex(
                self.combo_conversations.count() - 1
            )

        self.combo_conversations.blockSignals(False)
        self._refresh_messages()

    def refresh(self) -> None:
        '''Rebuild message list from the active conversation.'''
        self._refresh_messages()

    def current_conversation_id(self) -> str | None:
        '''Return the id selected in the combo (None if none).'''
        data = self.combo_conversations.currentData()
        if data is not None:
            return str(data)
        return None

    def set_busy(self, busy: bool) -> None:
        '''busy: Send->"Stop", disable edit/retry/version buttons.'''
        self._busy = busy
        self.btn_send.setText("Stop" if busy else "Send")
        for widget in self._busy_sensitive:
            widget.setEnabled(not busy)

    def show_confirm(self, payload: dict) -> None:
        '''Show the tool-confirmation banner.

        Args:
            payload: {"request_id", "call_id", "name", "arguments"}.
        '''
        request_id = payload.get("request_id", "")
        name = payload.get("name", "")
        arguments = payload.get("arguments", {})
        self._confirm_request_id = str(request_id)

        args_str = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        short_args = html.escape(args_str[:120])
        safe_name = html.escape(str(name))

        text = f"Agent wants to run <b>{safe_name}</b>"
        dim = f'<span style="color:#777; font-size:10pt;">{short_args}</span>'
        self.banner_text.setText(text + "<br>" + dim)
        self.banner.setVisible(True)

    def clear_confirm(self) -> None:
        '''Hide the confirm banner and uncheck always-box.'''
        self.banner.setVisible(False)
        self.banner_always.setChecked(False)
        self._confirm_request_id = None

    def show_error(self, text: str) -> None:
        '''Show an inline red strip above composer (hides on next send).'''
        self.error_strip.setText(text)
        self.error_strip.setVisible(True)

    def set_composer_text(self, text: str) -> None:
        '''Prefill composer (Edit flow).'''
        self.composer.setPlainText(text)

    def begin_edit(self, message_id: str) -> None:
        '''Enter edit mode: prefill the composer, show the cue label.'''
        self._edit_target_id = message_id
        conv = None
        if self._book is not None:
            conv = self._book.conversation(self.current_conversation_id())
        msg = conv.message(message_id) if conv is not None else None
        if msg is not None:
            first_text = next(
                (p.get("text", "") for p in msg.parts if p.get("type") == "text"),
                "",
            )
            if first_text:
                self.composer.setPlainText(first_text)
        self.composer.setFocus()
        self.edit_cue.setVisible(True)

    def cancel_edit(self) -> None:
        '''Exit edit mode (Esc in composer or cue-label click).'''
        self._edit_target_id = None
        self.edit_cue.setVisible(False)

    # ------------------------------------------------------ streaming area

    def stream_reset(self) -> None:
        '''Clear any previous live widget; create a new streaming container.'''
        self._stream_text = ""
        if self._live_widget is not None:
            self._live_widget.setParent(None)
            self._live_widget.deleteLater()
            self._live_widget = None

        self._live_widget = QWidget()
        live_layout = QVBoxLayout(self._live_widget)
        live_layout.setContentsMargins(4, 2, 4, 2)

        # Reasoning label (dim, italic, hidden until text arrives)
        self._live_reasoning_label = QLabel()
        self._live_reasoning_label.setStyleSheet(
            "color: #999; font-style: italic; font-size: 10pt;"
        )
        self._live_reasoning_label.setVisible(False)
        live_layout.addWidget(self._live_reasoning_label)

        # Tool lines layout
        self._live_tools_layout = QVBoxLayout()
        self._live_tools_layout.setSpacing(2)
        live_layout.addLayout(self._live_tools_layout)

        # Main text browser (self-sizing)
        self._live_browser = TextBrowserSized()
        self._live_browser.setStyleSheet(
            "background: transparent; border: none; font-size: 11pt;"
        )
        live_layout.addWidget(self._live_browser)

        # Insert after the last message widget (before stretch)
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, self._live_widget
        )
        self._scroll_to_bottom()

    def stream_token(self, text: str) -> None:
        '''Accumulate token text into the live browser.'''
        if self._live_browser is None:
            return
        self._stream_text += text
        self._live_browser.setMarkdown(self._stream_text)

    def stream_reasoning(self, text: str) -> None:
        '''Show reasoning text in the dim italic label.'''
        if self._live_reasoning_label is None:
            return
        truncated = text[-300:] if len(text) > 300 else text
        self._live_reasoning_label.setText(truncated)
        self._live_reasoning_label.setVisible(True)

    def stream_tool_start(self, call_id: str, name: str, arguments: object) -> None:
        '''Add a tool-start line to the live tools layout.'''
        if self._live_tools_layout is None:
            return
        args_str = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        short = args_str[:40]
        label = QLabel(f"\u2692\u200b {name} ({short})")
        label.setProperty("call_id", call_id)
        label.setStyleSheet("color: #888; font-size: 10pt;")

    def stream_tool_result(
        self,
        call_id: str,
        name: str,
        content: str,
        is_error: bool,
        images: list,
    ) -> None:
        '''Replace the matching tool_start line with a result indicator.

        Also decodes event ``images`` (``[(mime, b64), ...]``) into the
        preview cache so a later :meth:`refresh` can show them.
        '''
        if self._live_tools_layout is None:
            return
        prefix = "\u2714" if not is_error else "\u2718"
        color = "#b00" if is_error else "#0a6"
        for i in range(self._live_tools_layout.count()):
            item = self._live_tools_layout.itemAt(i)
            if item is None:
                continue
            lbl = item.widget()
            if isinstance(lbl, QLabel) and lbl.property("call_id") == call_id:
                lbl.setText(f"{prefix} {name}")
                lbl.setStyleSheet(f"color: {color}; font-size: 10pt;")
                return
        raws: list[bytes] = []
        for _mime, data_b64 in images or []:
            try:
                raws.append(base64.b64decode(data_b64))
            except Exception:  # noqa: BLE001 - a bad image must not break the chat
                pass
        if raws:
            self._image_cache[call_id] = raws

    def stream_end(self) -> None:
        '''Remove the live widget entirely and scroll to bottom.'''
        if self._live_widget is not None:
            self._live_widget.setParent(None)
            self._live_widget.deleteLater()
            self._live_widget = None
        self._scroll_to_bottom()

    def live_text(self) -> str:
        '''Return the concatenated streamed assistant text so far.'''
        return self._stream_text

    # --------------------------------------------------------- message refresh

    def _refresh_messages(self) -> None:
        '''Rebuild message widgets from the active conversation.'''
        cid = self.current_conversation_id()
        if not cid or self._book is None:
            self._hint_label.setVisible(True)
            self._clear_message_widgets()
            return

        conv = self._book.conversation(cid)
        if conv is None:
            self._hint_label.setVisible(True)
            self._clear_message_widgets()
            return

        messages = conv.active_messages()
        if not messages:
            self._hint_label.setVisible(True)
            self._clear_message_widgets()
            return

        self._hint_label.setVisible(False)
        self._clear_message_widgets()
        self._busy_sensitive = []

        for msg in messages:
            widget = self._render_message(msg, conv)
            self.messages_layout.insertWidget(self.messages_layout.count() - 1, widget)

        self._scroll_to_bottom()

    def _clear_message_widgets(self) -> None:
        '''Remove all message widgets from the layout (keep hint + stretch).

        Iterates backwards: ``setParent(None)`` removes the layout item,
        which would shift the indices of a forward loop.
        '''
        for i in reversed(range(self.messages_layout.count())):
            item = self.messages_layout.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if w is None or w is self._hint_label:
                continue
            w.setParent(None)
            w.deleteLater()

    def _scroll_to_bottom(self) -> None:
        '''Scroll the messages area to the bottom.'''
        vbar = self.messages_area.verticalScrollBar()
        vbar.setValue(vbar.maximum())

    # ------------------------------------------------------ message rendering

    def _render_message(self, msg: ChatMessage, conv: Conversation) -> QWidget:
        '''Render one message as a container widget. Returns the widget.'''
        container = QWidget()
        layout = QVBoxLayout(container)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(3)

        # Role caption
        role_label = QLabel(self._role_caption(msg.role))
        role_label.setStyleSheet("color: #666; font-weight: bold; font-size: 10pt;")
        layout.addWidget(role_label)

        # Parts
        for part in msg.parts:
            ptype = part.get("type", "")
            if ptype == "text":
                browser = TextBrowserSized()
                browser.setMarkdown(part["text"])
                browser.setStyleSheet(
                    "background: transparent; border: none; font-size: 11pt;"
                )
                layout.addWidget(browser)
            elif ptype == "tool_call":
                card = self._render_tool_call_card(part)
                layout.addWidget(card)
            elif ptype == "tool_result":
                card = self._render_tool_result_card(part)
                layout.addWidget(card)

        # User message buttons (hidden while busy)
        if msg.role == "user":
            btn_row = QHBoxLayout()
            btn_row.setSpacing(4)
            sensitive: list[QWidget] = []

            # Version chips
            versions = conv.user_versions(msg)
            if len(versions) > 1:
                current_idx = next(
                    (i for i, v in enumerate(versions) if v.id == msg.id), -1
                )
                if current_idx > 0:
                    prev_btn = QToolButton()
                    prev_btn.setText("\u25c0")
                    prev_btn.setToolTip("Previous version")
                    sib = versions[current_idx - 1]
                    prev_btn.clicked.connect(
                        lambda _, mid=sib.id: self.version_selected.emit(mid)
                    )
                    btn_row.addWidget(prev_btn)
                    sensitive.append(prev_btn)

                idx_label = QLabel(f"{current_idx + 1}/{len(versions)}")
                idx_label.setStyleSheet("color: #888; font-size: 9pt;")
                btn_row.addWidget(idx_label)

                if current_idx < len(versions) - 1:
                    next_btn = QToolButton()
                    next_btn.setText("\u25b6")
                    next_btn.setToolTip("Next version")
                    sib = versions[current_idx + 1]
                    next_btn.clicked.connect(
                        lambda _, mid=sib.id: self.version_selected.emit(mid)
                    )
                    btn_row.addWidget(next_btn)
                    sensitive.append(next_btn)

            # Edit button
            edit_btn = QPushButton("Edit")
            edit_btn.setFixedSize(60, 24)
            edit_btn.clicked.connect(lambda _, mid=msg.id: self.begin_edit(mid))
            btn_row.addStretch()
            btn_row.addWidget(edit_btn)
            sensitive.append(edit_btn)

            # Retry button
            retry_btn = QPushButton("Retry")
            retry_btn.setFixedSize(60, 24)

            def _retry(cid: str = msg.id) -> None:
                self.retry_requested.emit(cid)

            retry_btn.clicked.connect(_retry)
            btn_row.addWidget(retry_btn)
            sensitive.append(retry_btn)

            layout.addLayout(btn_row)
            self._busy_sensitive.extend(sensitive)

        return container

    def _role_caption(self, role: str) -> str:
        '''Return the display caption for a role.'''
        if role == "user":
            return "You"
        if role == "assistant":
            return "Assistant"
        return "Tool"

    def _render_tool_call_card(self, part: dict) -> QWidget:
        '''Render a collapsible tool-call card (collapsed by default).'''
        name = part.get("name", "")
        arguments = part.get("arguments", {})

        card = QFrame()
        card.setStyleSheet(
            "QFrame { border: 1px solid #ddd; border-radius: 4px; "
            "background: #fafafa; }"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        # Header button (collapsible toggle)
        args_list = arguments if isinstance(arguments, list) else []
        n_args = len(args_list) if isinstance(args_list, list) else 0
        args_str = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        short = args_str[:40]

        header_btn = QToolButton()
        header_btn.setCheckable(True)
        header_btn.setChecked(False)
        title = f"\u25b6 \u2692\u200b {name} ({n_args} args)"
        header_btn.setText(title + " " + short)
        header_btn.setStyleSheet(
            "QToolButton { text-align: left; font-size: 11pt; "
            "background: transparent; border: none; color: #555; }"
        )

        # Body widget (JSON display)
        body = QTextBrowser()
        body.setReadOnly(True)
        md_json = json.dumps(arguments, ensure_ascii=False, indent=2)
        body.setMarkdown("```json\n" + md_json + "\n```")
        body.setStyleSheet(
            "background: #f5f5f5; border: none; font-size: 10pt; "
            "font-family: monospace; color: #666;"
        )
        body.setMaximumHeight(120)

        header_btn.toggled.connect(body.setVisible)
        body.setVisible(False)
        layout.addWidget(header_btn)
        layout.addWidget(body)

        return card

    def _render_tool_result_card(self, part: dict) -> QWidget:
        '''Render a collapsible tool-result card.'''
        call_id = part.get("call_id", "")
        name = part.get("name", "")
        content = part.get("content", "")
        is_error = part.get("is_error", False)

        header_text = "\u2714" if not is_error else "\u2718"
        header_color = "#0a6" if not is_error else "#d02020"

        card = QFrame()
        card.setStyleSheet(
            "QFrame { border: 1px solid #ddd; border-radius: 4px; "
            "background: #fafafa; }"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        header_btn = QToolButton()
        header_btn.setCheckable(True)
        header_btn.setChecked(False)
        header_btn.setText(f"{header_text} {name}")
        header_btn.setStyleSheet(
            f"QToolButton {{ text-align: left; font-size: 11pt; "
            f"background: transparent; border: none; color: {header_color}; }}"
        )

        # Body
        body_widget = QWidget()
        body_layout = QVBoxLayout(body_widget)
        body_layout.setContentsMargins(4, 2, 4, 2)

        content_browser = QTextBrowser()
        content_browser.setReadOnly(True)
        content_browser.setMarkdown(content if content else "(empty)")
        content_browser.setStyleSheet(
            "background: #f5f5f5; border: none; font-size: 10pt; "
            "font-family: monospace; color: #666;"
        )
        body_layout.addWidget(content_browser)

        # Images from cache (populated by stream_tool_result; screenshots
        # are not persisted, so historical entries simply find nothing).
        for raw in self._image_cache.get(call_id, []):
            try:
                pixmap = QPixmap()
                pixmap.loadFromData(raw)
                if pixmap.isNull():
                    continue
                max_w = 256
                if pixmap.width() > max_w:
                    ratio = max_w / pixmap.width()
                    pixmap = pixmap.scaled(
                        int(pixmap.width() * ratio),
                        int(pixmap.height() * ratio),
                        Qt.AspectRatioMode.KeepAspectRatio,
                    )
                img_label = QLabel()
                img_label.setPixmap(pixmap)
                body_layout.addWidget(img_label)
            except Exception:  # noqa: BLE001
                pass

        header_btn.toggled.connect(body_widget.setVisible)
        body_widget.setVisible(False)
        layout.addWidget(header_btn)
        layout.addWidget(body_widget)

        return card


class TextBrowserSized(QTextBrowser):
    '''A QTextBrowser that auto-sizes to its document content.'''

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.document().documentLayout().documentSizeChanged.connect(
            self._on_doc_size_changed
        )

    def _on_doc_size_changed(self, size: Any) -> None:
        '''Resize to the document height (size is a QSizeF).'''
        self.setFixedHeight(int(size.height()) + 4)
