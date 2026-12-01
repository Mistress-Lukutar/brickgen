'''
File:   chat_panel.py
Brief:  AI chat sidebar panel: conversation list (history drawer), message
        rendering with messenger-style bubbles, composer, streaming, and
        tool-confirmation banner.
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
from datetime import datetime
from typing import Any, Optional

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QPalette, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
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
    '''AI chat sidebar panel with conversation history drawer, message
    rendering (messenger-style bubbles), composer, streaming area, and
    tool-confirmation banner.

    Signals:
        send_requested(str):         Composer text (normal send).
        stop_requested():            Send button pressed while busy.
        edit_requested(str, str):    (message_id, new_text) — edited resend.
        retry_requested(str):        (message_id) — resend unchanged.
        version_selected(str):       (message_id) — user picked a sibling.
        conversation_switched(str):  (conversation_id) — list selection changed.
        conversation_created():      "+" button.
        conversation_deleted(str):   (conversation_id) — delete button on row.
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
        self._bubble_wrappers: list[QWidget] = []

        self.setMinimumWidth(300)
        self._apply_styles()
        self._build_ui()

    # --------------------------------------------------------- palette helper

    def _c(self, role: QPalette.ColorRole) -> str:
        '''Return the hex name of a palette color role.'''
        return self.palette().color(role).name()

    def _apply_styles(self) -> None:
        '''Compute palette-derived colors once at build time.'''
        c = self._c
        self._col_base = c(QPalette.ColorRole.Base)
        self._col_window = c(QPalette.ColorRole.Window)
        self._col_text = c(QPalette.ColorRole.Text)
        self._col_windowtext = c(QPalette.ColorRole.WindowText)
        self._col_button = c(QPalette.ColorRole.Button)
        self._col_button_text = c(QPalette.ColorRole.ButtonText)
        self._col_mid = c(QPalette.ColorRole.Mid)
        self._col_midlight = c(QPalette.ColorRole.Midlight)
        self._col_highlight = c(QPalette.ColorRole.Highlight)
        self._col_highlight_text = c(QPalette.ColorRole.HighlightedText)
        self._col_light = c(QPalette.ColorRole.Light)

    def changeEvent(self, event: Any) -> None:
        '''Re-apply palette-derived styles on theme change.'''
        from PySide6.QtCore import QEvent

        if isinstance(event, QEvent) and event.type() == QEvent.Type.PaletteChange:
            self._apply_styles()
            self.refresh()
        super().changeEvent(event)

    # ------------------------------------------------------------------ UI

    def _build_ui(self) -> None:
        '''Build the complete widget tree.'''
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        # ---- Header bar (fixed height ~34px) ----
        header = QFrame()
        header.setFixedHeight(34)
        header.setStyleSheet(
            f"QFrame {{ background: {self._col_button}; "
            f"border-bottom: 1px solid {self._col_mid}; }}"
        )
        header_layout = QHBoxLayout(header)
        header_layout.setContentsMargins(6, 2, 6, 2)
        header_layout.setSpacing(4)

        self.btn_history = QToolButton()
        self.btn_history.setText("\u2630")
        self.btn_history.setToolTip("Past chats")
        self.btn_history.setCheckable(True)
        self.btn_history.clicked.connect(self._on_history_toggle)
        header_layout.addWidget(self.btn_history)

        self.title_label = QLabel()
        self.title_label.setStyleSheet(
            f"color: {self._col_button_text}; font-size: 11pt; font-weight: bold;"
        )
        self.title_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title_label.setWordWrap(False)
        header_layout.addWidget(self.title_label)

        self.btn_new_chat = QToolButton()
        self.btn_new_chat.setText("+")
        self.btn_new_chat.setToolTip("New chat")
        self.btn_new_chat.clicked.connect(self.conversation_created.emit)
        header_layout.addWidget(self.btn_new_chat)

        layout.addWidget(header)

        # ---- History drawer (hidden by default, max ~200px) ----
        self.history_drawer = QFrame()
        self.history_drawer.setVisible(False)
        self.history_drawer.setMinimumHeight(34)
        self.history_drawer.setMaximumHeight(200)
        self.history_drawer.setStyleSheet(
            f"QFrame {{ background: {self._col_window}; "
            f"border-bottom: 1px solid {self._col_mid}; }}"
        )
        drawer_layout = QVBoxLayout(self.history_drawer)
        drawer_layout.setContentsMargins(4, 2, 4, 2)

        self.chat_list = QListWidget()
        self.chat_list.setFrameShape(QFrame.Shape.NoFrame)
        self.chat_list.setStyleSheet(
            f"QListWidget {{ background: {self._col_window}; "
            f"border: none; color: {self._col_windowtext}; font-size: 9pt; }}"
            f"QListWidget::item {{ height: 44px; padding: 4px; }} "
            f"QListWidget::item:selected {{ background: {self._col_mid}; }}"
        )
        self.chat_list.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.chat_list.currentRowChanged.connect(self._on_chat_list_changed)
        drawer_layout.addWidget(self.chat_list)

        layout.addWidget(self.history_drawer)

        # ---- Messages area (scrollable, stretch factor 1) ----
        self.messages_area = QScrollArea()
        self.messages_area.setFrameShape(QFrame.Shape.NoFrame)
        self.messages_area.setHorizontalScrollBarPolicy(
            Qt.ScrollBarPolicy.ScrollBarAlwaysOff
        )
        self.messages_area.setWidgetResizable(True)

        msg_container = QWidget()
        self.messages_layout = QVBoxLayout(msg_container)
        self.messages_layout.setContentsMargins(8, 8, 8, 8)
        self.messages_layout.setSpacing(8)

        # Empty hint (shown when no messages)
        self._hint_label = QLabel("No messages yet\nAsk the agent to build something")
        self._hint_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._hint_label.setStyleSheet(
            f"color: {self._col_mid}; font-size: 10pt; font-style: italic;"
        )
        self._hint_label.setVisible(False)
        self.messages_layout.insertWidget(0, self._hint_label)

        # Hidden stretch placeholder at end of messages layout
        self._hint_stretch = QWidget()
        self._hint_stretch.setFixedHeight(4)
        self.messages_layout.addWidget(self._hint_stretch)

        self.messages_area.setWidget(msg_container)
        layout.addWidget(self.messages_area, 1)  # stretch factor 1
        # Bubble caps must track the real viewport size, which settles only
        # after the layout activates (the panel's own resizeEvent fires too
        # early for that).
        self.messages_area.viewport().installEventFilter(self)

        # ---- Over-the-composer stack (hidden by default) ----

        # Error strip (dark red card)
        self.error_strip = QLabel()
        self.error_strip.setVisible(False)
        self.error_strip.setStyleSheet(
            "background: #5a2323; color: #ffb0b0; padding: 6px; "
            "border-radius: 4px; font-size: 11pt;"
        )
        layout.addWidget(self.error_strip)

        # Edit cue
        self.edit_cue = QLabel("\u270e\u200b Editing message \u2014 Esc to cancel")
        self.edit_cue.setStyleSheet(
            f"color: {self._col_mid}; font-style: italic; padding: 2px;"
        )
        self.edit_cue.setVisible(False)
        self.edit_cue.mousePressEvent = lambda _: self.cancel_edit()  # type: ignore[assignment]
        layout.addWidget(self.edit_cue)

        # Confirm banner (card with amber left border)
        self.banner = QFrame()
        self.banner.setVisible(False)
        self.banner.setStyleSheet(
            f"QFrame {{ background: {self._col_midlight}; "
            "border-left: 3px solid #d9a441; "
            f"border-radius: 6px; padding: 8px; }}"
        )
        banner_layout = QVBoxLayout(self.banner)
        banner_layout.setSpacing(4)

        self.banner_text = QLabel()
        self.banner_text.setWordWrap(True)
        self.banner_text.setStyleSheet("font-size: 11pt;")
        banner_layout.addWidget(self.banner_text)

        self.banner_always = QCheckBox("Always allow this tool this session")
        banner_layout.addWidget(self.banner_always)

        btn_row = QHBoxLayout()
        btn_approve = QPushButton("\u2713 Approve")
        btn_approve.setStyleSheet(
            "background: #2e7d32; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 4px 12px;"
        )
        btn_approve.clicked.connect(self._on_banner_approve)
        btn_row.addWidget(btn_approve)

        self.banner_deny = QPushButton("\u2717 Deny")
        self.banner_deny.setStyleSheet(
            "background: #c62828; color: white; font-weight: bold; "
            "border-radius: 4px; padding: 4px 12px;"
        )
        self.banner_deny.clicked.connect(self._on_banner_deny)
        btn_row.addWidget(self.banner_deny)

        banner_layout.addLayout(btn_row)
        layout.addWidget(self.banner)

        # ---- Composer row (pinned at bottom, NO trailing stretch) ----
        composer_outer = QHBoxLayout()
        composer_outer.setContentsMargins(6, 4, 6, 6)
        composer_outer.setSpacing(6)

        self.composer = QPlainTextEdit()
        self.composer.setPlaceholderText("Ask the agent\u2026  (Ctrl+Enter)")
        self.composer.setMinimumHeight(44)
        self.composer.setMaximumHeight(120)
        from PySide6.QtWidgets import QSizePolicy as QSp

        self.composer.setSizePolicy(QSp.Policy.Expanding, QSp.Policy.Preferred)
        self.composer.setStyleSheet(
            f"QPlainTextEdit {{ padding: 6px; background: {self._col_base}; "
            f"border: 1px solid {self._col_mid}; border-radius: 6px; }} "
            f"QPlainTextEdit:focus {{ border: 1px solid {self._col_highlight}; }}"
        )
        self.composer.keyPressEvent = self._composer_key_event  # type: ignore[method-assign]
        composer_outer.addWidget(self.composer)

        self.btn_send = QPushButton("Send")
        self.btn_send.setFixedWidth(64)
        self.btn_send.setStyleSheet(
            f"background: {self._col_highlight}; color: {self._col_highlight_text}; "
            "font-weight: bold; border-radius: 6px; padding: 6px;"
        )
        self.btn_send.clicked.connect(self._on_send_clicked)
        composer_outer.addWidget(self.btn_send)

        layout.addLayout(composer_outer)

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

    def _on_history_toggle(self) -> None:
        '''Toggle history drawer visibility.'''
        self.history_drawer.setVisible(self.history_drawer.isHidden())

    def _on_chat_list_changed(self, row: int) -> None:
        '''List selection changed by user: emit conversation_switched.'''
        item = self.chat_list.item(row)
        if item is not None:
            cid = item.data(Qt.ItemDataRole.UserRole)
            if cid is not None:
                self._update_title_label()
                self.conversation_switched.emit(str(cid))

    def _on_delete_clicked(self, row: int) -> None:
        '''Delete button on a history row emitted.'''
        item = self.chat_list.item(row)
        if item is not None:
            cid = item.data(Qt.ItemDataRole.UserRole)
            if cid is not None:
                self.conversation_deleted.emit(str(cid))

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
        '''Bind a new ChatBook and do a full rebuild (list + messages).'''
        self._book = book
        old_id = self.current_conversation_id()

        self.chat_list.blockSignals(True)
        self.chat_list.clear()
        for i, conv in enumerate(book.conversations):
            # No display text: the row widget below paints title+date; the
            # list's own item text would render a duplicate underneath.
            item = QListWidgetItem()
            item.setData(Qt.ItemDataRole.UserRole, conv.id)
            # Build custom widget: [vbox(title, date), stretch, delete-btn]
            row_widget = QWidget()
            row_widget.setStyleSheet(
                f"QWidget {{ background: transparent; color: {self._col_windowtext}; }}"
            )
            row_layout = QHBoxLayout(row_widget)
            row_layout.setContentsMargins(4, 2, 4, 2)
            row_layout.setSpacing(4)

            info_vbox = QVBoxLayout()
            info_vbox.setSpacing(1)
            title_lbl = QLabel(conv.title)
            title_lbl.setStyleSheet(
                f"font-weight: bold; font-size: 9pt; background: transparent; "
                f"color: {self._col_windowtext};"
            )
            info_vbox.addWidget(title_lbl)

            date_lbl = self._format_date(conv.updated_at)
            date_l = QLabel(date_lbl)
            date_l.setStyleSheet(
                f"color: {self._col_mid}; font-size: 8pt; background: transparent;"
            )
            info_vbox.addWidget(date_l)

            row_layout.addLayout(info_vbox)
            row_layout.addStretch()

            del_btn = QToolButton()
            del_btn.setText("\u2715")
            del_btn.setToolTip("Delete conversation")
            del_btn.setStyleSheet(
                f"color: {self._col_mid}; font-size: 10pt; "
                "border: none; background: transparent;"
            )
            del_btn.setFixedSize(24, 24)
            del_btn.clicked.connect(lambda checked, ri=i: self._on_delete_clicked(ri))
            row_layout.addWidget(del_btn)

            self.chat_list.addItem(item)
            self.chat_list.setItemWidget(item, row_widget)

        # Try to keep selection by previous id; else last; else nothing.
        selected = False
        if old_id:
            for i in range(self.chat_list.count()):
                it = self.chat_list.item(i)
                if it is not None and it.data(Qt.ItemDataRole.UserRole) == old_id:
                    self.chat_list.setCurrentRow(i)
                    selected = True
                    break
        if not selected and self.chat_list.count() > 0:
            self.chat_list.setCurrentRow(self.chat_list.count() - 1)

        self.chat_list.blockSignals(False)
        self._update_title_label()
        self._refresh_messages()

    def _format_date(self, iso_str: str) -> str:
        '''Format an ISO datetime string as "MM-DD HH:MM".'''
        try:
            dt = datetime.fromisoformat(iso_str)
            return dt.strftime("%m-%d %H:%M")
        except (ValueError, TypeError):
            return str(iso_str)[:16]

    def refresh(self) -> None:
        '''Rebuild message list from the active conversation.'''
        self._refresh_messages()

    def current_conversation_id(self) -> str | None:
        '''Return the id selected in the chat list (None if none).'''
        row = self.chat_list.currentRow()
        item = self.chat_list.item(row)
        if item is not None:
            data = item.data(Qt.ItemDataRole.UserRole)
            if data is not None:
                return str(data)
        return None

    def set_busy(self, busy: bool) -> None:
        '''busy: Send->"Stop", disable edit/retry/version buttons.'''
        self._busy = busy
        self.btn_send.setText("Stop" if busy else "Send")
        if busy:
            self.btn_send.setStyleSheet(
                f"background: #a03030; color: {self._col_highlight_text}; "
                "font-weight: bold; border-radius: 6px; padding: 6px;"
            )
        else:
            self.btn_send.setStyleSheet(
                f"background: {self._col_highlight}; "
                f"color: {self._col_highlight_text}; "
                "font-weight: bold; border-radius: 6px; padding: 6px;"
            )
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
        label = QLabel(f"\u2699\u200b {name} ({short})")
        label.setProperty("call_id", call_id)
        label.setStyleSheet("color: #888; font-size: 10pt;")
        self._live_tools_layout.addWidget(label)  # BUG FIX: was missing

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
        # BUG FIX: cache images FIRST, then update label (was early-returning)
        raws: list[bytes] = []
        for _mime, data_b64 in images or []:
            try:
                raws.append(base64.b64decode(data_b64))
            except Exception:  # noqa: BLE001 - a bad image must not break the chat
                pass
        if raws:
            self._image_cache[call_id] = raws

        prefix = "\u2714" if not is_error else "\u2718"
        color = "#b00" if is_error else "#3fa34d"
        for i in range(self._live_tools_layout.count()):
            item = self._live_tools_layout.itemAt(i)
            if item is None:
                continue
            lbl = item.widget()
            if isinstance(lbl, QLabel) and lbl.property("call_id") == call_id:
                lbl.setText(f"{prefix} {name}")
                lbl.setStyleSheet(f"color: {color}; font-size: 10pt;")
                return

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
        self._bubble_wrappers.clear()

        for msg in messages:
            widget = self._render_message(msg, conv)
            self.messages_layout.insertWidget(self.messages_layout.count() - 1, widget)

        self._update_bubble_widths()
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
            if w is None or w is self._hint_label or w is self._hint_stretch:
                continue
            w.setParent(None)
            w.deleteLater()

    def _scroll_to_bottom(self) -> None:
        '''Scroll the messages area to the bottom.'''
        vbar = self.messages_area.verticalScrollBar()
        vbar.setValue(vbar.maximum())

    def _update_title_label(self) -> None:
        '''Set title_label text with elision based on available width.'''
        if self._book is None:
            self.title_label.setText("")
            return
        cid = self.current_conversation_id()
        if not cid:
            self.title_label.setText("No chat selected")
            return
        conv = self._book.conversation(cid)
        if conv is None:
            self.title_label.setText("No chat selected")
            return
        fm = self.title_label.fontMetrics()
        available = self.title_label.width() - 16
        if available <= 0:
            # Not laid out yet (pre-first-show): show the full title.
            self.title_label.setText(conv.title)
            return
        elided = fm.elidedText(conv.title, Qt.TextElideMode.ElideRight, available)
        self.title_label.setText(elided if elided else conv.title)

    def _update_bubble_widths(self) -> None:
        '''Set max-width on all bubble wrappers based on viewport width.'''
        vp_w = self.messages_area.viewport().width()
        max_w = max(220, int(vp_w * 0.85)) if vp_w > 0 else 340
        for wrapper in self._bubble_wrappers:
            wrapper.setMaximumWidth(max_w)
        self._last_bubble_max_w = max_w

    def resizeEvent(self, event: Any) -> None:
        '''On resize, recompute bubble widths and header title elision.'''
        super().resizeEvent(event)
        if hasattr(self, '_bubble_wrappers'):
            self._update_bubble_widths()
            self._update_title_label()

    def eventFilter(self, obj: Any, event: Any) -> bool:
        '''Viewport resizes drive the bubble width cap (post-layout).'''
        from PySide6.QtCore import QEvent

        if (
            obj is self.messages_area.viewport()
            and isinstance(event, QEvent)
            and event.type() == QEvent.Type.Resize
        ):
            self._update_bubble_widths()
        return super().eventFilter(obj, event)

    # ------------------------------------------------------ message rendering

    def _render_message(self, msg: ChatMessage, conv: Conversation) -> QWidget:
        '''Render one message as a messenger-style bubble container.
        Returns the widget.'''
        is_user = msg.role == "user"

        # Column: role caption, bubble row, action row (user only).
        container = QWidget()
        column = QVBoxLayout(container)
        column.setContentsMargins(0, 2, 0, 2)
        column.setSpacing(2)

        # Role caption (tiny label above bubble, aligned with it)
        role_label = QLabel(self._role_caption(msg.role))
        role_label.setStyleSheet(f"color: {self._col_mid}; font-size: 8pt;")
        role_label.setAlignment(
            Qt.AlignmentFlag.AlignRight if is_user else Qt.AlignmentFlag.AlignLeft
        )
        column.addWidget(role_label)

        # Bubble frame
        bubble_bg = self._col_highlight if is_user else self._col_mid
        bubble_text = self._col_highlight_text if is_user else self._col_windowtext

        bubble_frame = QFrame()
        # Immediate cap from the last known viewport width; the viewport
        # resize event filter corrects it once the layout settles.
        bubble_frame.setMaximumWidth(getattr(self, '_last_bubble_max_w', 300))
        bubble_frame.setStyleSheet(
            f"QFrame {{ background: {bubble_bg}; border-radius: 12px; "
            f"color: {bubble_text}; padding: 8px 12px; }}"
        )
        bubble_layout = QVBoxLayout(bubble_frame)
        bubble_layout.setContentsMargins(0, 0, 0, 0)
        bubble_layout.setSpacing(4)

        # Parts inside bubble
        for part in msg.parts:
            ptype = part.get("type", "")
            if ptype == "text":
                browser = TextBrowserSized()
                browser.setMarkdown(part["text"])
                browser.setStyleSheet(
                    "background: transparent; border: none; font-size: 11pt;"
                )
                bubble_layout.addWidget(browser)
            elif ptype == "tool_call":
                card = self._render_tool_call_card(part, dark=True)
                bubble_layout.addWidget(card)
            elif ptype == "tool_result":
                card = self._render_tool_result_card(part, dark=True)
                bubble_layout.addWidget(card)

        bubble_row = QHBoxLayout()
        bubble_row.setContentsMargins(0, 0, 0, 0)
        bubble_row.setSpacing(0)
        if is_user:
            bubble_row.addStretch(1)
            bubble_row.addWidget(bubble_frame)
        else:
            bubble_row.addWidget(bubble_frame)
            bubble_row.addStretch(1)
        column.addLayout(bubble_row)

        # User message action row under the bubble (hidden while busy)
        if is_user:
            btn_row = QHBoxLayout()
            btn_row.setSpacing(4)
            btn_row.setAlignment(Qt.AlignmentFlag.AlignRight)
            sensitive: list[QWidget] = []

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
                idx_label.setStyleSheet(f"color: {self._col_mid}; font-size: 9pt;")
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

            flat_btn_qss = (
                f"QToolButton {{ background: transparent; color: {self._col_mid}; "
                f"border: none; font-size: 9pt; }}"
                f"QToolButton:hover {{ color: {self._col_text}; }}"
            )

            edit_btn = QToolButton()
            edit_btn.setText("Edit")
            edit_btn.setFixedSize(48, 20)
            edit_btn.setStyleSheet(flat_btn_qss)
            edit_btn.clicked.connect(lambda _, mid=msg.id: self.begin_edit(mid))
            btn_row.addWidget(edit_btn)
            sensitive.append(edit_btn)

            retry_btn = QToolButton()
            retry_btn.setText("Retry")
            retry_btn.setFixedSize(48, 20)
            retry_btn.setStyleSheet(flat_btn_qss)

            def _retry(cid: str = msg.id) -> None:
                self.retry_requested.emit(cid)

            retry_btn.clicked.connect(_retry)
            btn_row.addWidget(retry_btn)
            sensitive.append(retry_btn)

            column.addLayout(btn_row)
            self._busy_sensitive.extend(sensitive)

        self._bubble_wrappers.append(bubble_frame)

        return container

    def _role_caption(self, role: str) -> str:
        '''Return the display caption for a role.'''
        if role == "user":
            return "You"
        if role == "assistant":
            return "Assistant"
        return "Tool"

    def _render_tool_call_card(self, part: dict, dark: bool = False) -> QWidget:
        '''Render a collapsible tool-call card.'''
        name = part.get("name", "")
        arguments = part.get("arguments", {})

        bg = self._col_window if dark else "#fafafa"
        border = self._col_mid if dark else "#ddd"

        card = QFrame()
        card.setStyleSheet(
            f"QFrame {{ border: 1px solid {border}; border-radius: 8px; "
            f"background: {bg}; }}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        args_list = arguments if isinstance(arguments, list) else []
        n_args = len(args_list) if isinstance(args_list, list) else 0
        args_str = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        short = args_str[:40]

        header_btn = QToolButton()
        header_btn.setCheckable(True)
        header_btn.setChecked(False)
        title = f"\u25b6 \u2699\u200b {name} ({n_args} args)"
        if short:
            title += " " + short
        header_btn.setText(title)
        header_btn.setStyleSheet(
            f"QToolButton {{ text-align: left; font-size: 11pt; "
            f"background: transparent; border: none; color: {self._col_mid}; }}"
        )

        body = QTextBrowser()
        body.setReadOnly(True)
        md_json = json.dumps(arguments, ensure_ascii=False, indent=2)
        body.setMarkdown("```json\n" + md_json + "\n```")
        body.setStyleSheet(
            f"background: {self._col_base}; border: none; font-size: 10pt; "
            "font-family: monospace; color: #666;"
        )
        body.setMaximumHeight(140)

        header_btn.toggled.connect(body.setVisible)
        body.setVisible(False)
        layout.addWidget(header_btn)
        layout.addWidget(body)

        return card

    def _render_tool_result_card(self, part: dict, dark: bool = False) -> QWidget:
        '''Render a collapsible tool-result card.'''
        call_id = part.get("call_id", "")
        name = part.get("name", "")
        content = part.get("content", "")
        is_error = part.get("is_error", False)

        header_color = "#3fa34d" if not is_error else "#d04040"
        bg = self._col_window if dark else "#fafafa"
        border = self._col_mid if dark else "#ddd"

        card = QFrame()
        card.setStyleSheet(
            f"QFrame {{ border: 1px solid {border}; border-radius: 8px; "
            f"background: {bg}; }}"
        )
        layout = QVBoxLayout(card)
        layout.setContentsMargins(6, 4, 6, 4)
        layout.setSpacing(2)

        header_text = "\u2714" if not is_error else "\u2718"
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
            f"background: {self._col_base}; border: none; font-size: 10pt; "
            "font-family: monospace; color: #666;"
        )
        body_layout.addWidget(content_browser)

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
        # Auto-height: scrollbars can never be needed; without this the
        # fractional document height flickers bars on.
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.document().documentLayout().documentSizeChanged.connect(
            self._on_doc_size_changed
        )

    def _on_doc_size_changed(self, size: Any) -> None:
        '''Resize to the document height (size is a QSizeF).

        The bonus covers the document margin on both sides plus the frame;
        without it the last wrapped line clips after a width change.
        '''
        self.setFixedHeight(int(size.height()) + 14)
