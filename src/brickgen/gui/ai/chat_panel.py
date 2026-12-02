'''
File:   chat_panel.py
Brief:  AI chat sidebar panel: conversation list (history drawer), message
        rendering with messenger-style bubbles, composer, streaming, and
        tool-confirmation banner.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1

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
from PySide6.QtGui import QColor, QPalette, QPixmap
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
    QSizePolicy,
    QTextBrowser,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from brickgen.services.ai.chat_models import ChatBook, ChatMessage, Conversation

logger = logging.getLogger(__name__)


# ------------------------------------------------------------------ ToolActivityCard


class _ToolRow:
    '''Internal state for one tool-call row inside a ToolActivityCard.'''

    __slots__ = (
        "header_btn",
        "status_label",
        "body_layout",
        "args_browser",
        "result_browser",
        "image_labels",
        "call_id",
        "name",
        "status",
    )

    def __init__(
        self,
        header_btn: QToolButton,
        status_label: QLabel,
        body_layout: QVBoxLayout,
        args_browser: QTextBrowser,
    ) -> None:
        self.header_btn = header_btn
        self.status_label = status_label
        self.body_layout = body_layout
        self.args_browser = args_browser
        self.result_browser: Optional[QTextBrowser] = None
        self.image_labels: list[QLabel] = []
        self.call_id = ""
        self.name = ""
        self.status = "pending"  # pending | success | error


class ToolActivityCard(QWidget):
    '''Grouped, collapsible card listing tool calls as rows.

    Used both by the final render and the live streaming area so that
    streaming looks identical to the final state.

    Args:
        colors: Dict with keys "window", "base", "mid", "windowtext",
            "text", "muted", "success", "error" (hex strings).
        parent: Optional parent widget.
    '''

    def __init__(self, colors: dict[str, str], parent: QWidget | None = None) -> None:  # noqa: A002
        super().__init__(parent)
        self._colors = colors
        self._rows: dict[str, _ToolRow] = {}

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

    # ---------------------------------------------------------- public API

    def add_pending_call(self, call_id: str, name: str, arguments: object) -> None:
        '''Append a pending tool-call row. No-op if call_id already present.'''
        if call_id in self._rows:
            return

        header_frame = QFrame()
        header_frame.setStyleSheet(
            f"QFrame {{ border: 1px solid {self._colors['mid']}; "
            f"border-radius: 8px; background: {self._colors['window']}; }}"
        )
        header_layout = QHBoxLayout(header_frame)
        header_layout.setContentsMargins(6, 4, 6, 4)
        header_layout.setSpacing(4)

        # Left: checkable arrow button + name. The tool button style MUST be
        # TextBesideIcon: with the default IconOnly the arrow counts as the
        # icon and the tool name text is never drawn.
        arrow_btn = QToolButton()
        arrow_btn.setCheckable(True)
        arrow_btn.setChecked(False)
        arrow_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        arrow_btn.setArrowType(Qt.ArrowType.RightArrow)
        arrow_btn.setText(f"\u2699\u200b {name}")
        arrow_btn.setStyleSheet(
            f"QToolButton {{ text-align: left; font-size: 11pt; "
            f"background: transparent; border: none; "
            f"color: {self._colors['windowtext']}; }}"
        )

        status_label = QLabel("\u2026")
        status_label.setStyleSheet(f"color: {self._colors['muted']}; font-size: 10pt;")
        status_label.setAlignment(Qt.AlignmentFlag.AlignRight)

        header_layout.addWidget(arrow_btn)
        header_layout.addStretch()
        header_layout.addWidget(status_label)

        # Body (hidden by default)
        body_widget = QWidget()
        body_layout = QVBoxLayout(body_widget)
        body_layout.setContentsMargins(4, 2, 4, 2)
        body_layout.setSpacing(4)

        args_browser = QTextBrowser()
        args_browser.setReadOnly(True)
        md_json = (
            "```json\n" + json.dumps(arguments, ensure_ascii=False, indent=2) + "\n```"
        )
        args_browser.setMarkdown(md_json)
        args_browser.setStyleSheet(
            f"background: {self._colors['base']}; border: none; "
            f"font-size: 10pt; font-family: monospace; "
            f"color: {self._colors['text']};"
        )
        args_browser.setMaximumHeight(140)
        body_layout.addWidget(args_browser)

        arrow_btn.toggled.connect(body_widget.setVisible)
        body_widget.setVisible(False)

        layout = self.layout()
        assert layout is not None
        layout.addWidget(header_frame)
        layout.addWidget(body_widget)

        row = _ToolRow(arrow_btn, status_label, body_layout, args_browser)
        row.call_id = call_id
        row.name = name
        self._rows[call_id] = row

    def finish_call(
        self,
        call_id: str,
        name: str,
        content: str,
        is_error: bool,
        image_raws: list[bytes],
    ) -> None:
        '''Set status and append result block + images to the row body.

        If the call_id is unknown, first creates a pending row defensively.
        '''
        if call_id not in self._rows:
            self.add_pending_call(call_id, name, {})

        row = self._rows[call_id]

        # Update status indicator
        if is_error:
            row.status_label.setText("\u2718")
            row.status_label.setStyleSheet(
                f"color: {self._colors['error']}; font-size: 10pt;"
            )
        else:
            row.status_label.setText("\u2714")
            row.status_label.setStyleSheet(
                f"color: {self._colors['success']}; font-size: 10pt;"
            )
        row.status = "error" if is_error else "success"

        # Result block
        result_browser = QTextBrowser()
        result_browser.setReadOnly(True)
        result_browser.setMarkdown(content if content else "(empty)")
        result_browser.setStyleSheet(
            f"background: {self._colors['base']}; border: none; "
            f"font-size: 10pt; font-family: monospace;"
        )
        if is_error:
            result_browser.setStyleSheet(
                result_browser.styleSheet() + f"; color: {self._colors['error']};"
            )
        result_browser.setMaximumHeight(200)
        row.body_layout.addWidget(result_browser)
        row.result_browser = result_browser

        # Image labels (same scale-to-256px logic as _render_tool_result_card)
        for raw in image_raws:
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
                row.body_layout.addWidget(img_label)
                row.image_labels.append(img_label)
            except Exception:  # noqa: BLE001
                pass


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
        self._live_reasoning_toggle: Optional[QToolButton] = None
        self._live_reasoning_body: Optional[QTextBrowser] = None
        self._stream_reasoning_text = ""
        self._live_tools_card: Optional[ToolActivityCard] = None
        self._live_text_browser: Optional[TextBrowserSized] = None
        self._live_echo_text: Optional[str] = None
        self._live_conv_id: Optional[str] = None
        self._live_bubble_frame: Optional[QFrame] = None
        self._pending_first_refresh: bool = False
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

    def _mix(self, fg: QColor, bg: QColor, ratio: float) -> str:
        '''Blend fg toward bg by ratio (0..1) and return a hex color.'''
        r = round(fg.red() + (bg.red() - fg.red()) * ratio)
        g = round(fg.green() + (bg.green() - fg.green()) * ratio)
        b = round(fg.blue() + (bg.blue() - fg.blue()) * ratio)
        return QColor(r, g, b).name()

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

        pal = self.palette()
        win = pal.color(QPalette.ColorRole.Window)
        wt = pal.color(QPalette.ColorRole.WindowText)
        dark = win.lightness() < 128
        self._col_muted = self._mix(wt, win, 0.40)
        self._col_dim = self._mix(wt, win, 0.55)
        self._col_bubble = self._mix(win, wt, 0.14)
        self._col_error = '#ff7575' if dark else '#b00000'
        self._col_success = '#4cc15e' if dark else '#3fa34d'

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
            f"color: {self._col_muted}; font-size: 10pt; font-style: italic;"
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
            f"color: {self._col_muted}; font-style: italic; padding: 2px;"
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
        self.composer.setPlaceholderText(
            "Ask the agent\u2026  (Enter \u2014 send, Shift+Enter \u2014 newline)"
        )
        self.composer.setMinimumHeight(44)
        self.composer.setMaximumHeight(120)
        self.composer.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred
        )
        self.composer.setStyleSheet(
            f"QPlainTextEdit {{ padding: 6px; background: {self._col_base}; "
            f"border: 1px solid {self._col_mid}; border-radius: 6px; }} "
            f"QPlainTextEdit:focus {{ border: 1px solid {self._col_highlight}; }}"
        )
        self.composer.keyPressEvent = self._composer_key_event  # type: ignore[method-assign]
        self.composer.textChanged.connect(self._on_composer_text_changed)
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
        '''Enter sends, Shift+Enter inserts a newline; Esc cancels edit.'''
        from PySide6.QtCore import Qt as QtCoreQt
        from PySide6.QtGui import QKeyEvent

        if isinstance(event, QKeyEvent):
            if event.key() in (
                QtCoreQt.Key.Key_Return,
                QtCoreQt.Key.Key_Enter,
            ) and not (event.modifiers() & QtCoreQt.KeyboardModifier.ShiftModifier):
                self._on_send_clicked()
                return
            if event.key() == QtCoreQt.Key.Key_Escape and self._edit_target_id:
                self.cancel_edit()
                return

        # Fall through to normal key handling (Shift+Enter newline etc.)
        QPlainTextEdit.keyPressEvent(self.composer, event)  # type: ignore[arg-type]

    def _on_composer_text_changed(self) -> None:
        '''Grow the composer with its content (44..120 px), then scroll.'''
        doc_h = int(self.composer.document().size().height())
        new_h = max(44, min(120, doc_h + 14))
        if new_h != self.composer.height():
            self.composer.setFixedHeight(new_h)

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
                f"color: {self._col_muted}; font-size: 8pt; background: transparent;"
            )
            info_vbox.addWidget(date_l)

            row_layout.addLayout(info_vbox)
            row_layout.addStretch()

            del_btn = QToolButton()
            del_btn.setText("\u2715")
            del_btn.setToolTip("Delete conversation")
            del_btn.setStyleSheet(
                f"color: {self._col_muted}; font-size: 10pt; "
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
        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

        request_id = payload.get("request_id", "")
        name = payload.get("name", "")
        arguments = payload.get("arguments", {})
        self._confirm_request_id = str(request_id)

        args_str = json.dumps(arguments, ensure_ascii=False, separators=(",", ":"))
        short_args = html.escape(args_str[:120])
        safe_name = html.escape(str(name))

        text = f"Agent wants to run <b>{safe_name}</b>"
        dim = (
            f'<span style="color:{self._col_muted}; font-size:10pt;">'
            f'{short_args}</span>'
        )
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

    def stream_reset(self, user_text: str = "") -> None:
        '''Clear any previous live widget; create a new streaming container.

        Args:
            user_text: Optional just-sent message text to echo as a bubble.
        '''
        self._hint_label.setVisible(False)
        self._stream_text = ""
        if self._live_widget is not None:
            self._live_widget.setParent(None)
            self._live_widget.deleteLater()
            self._live_widget = None

        # State for edit re-anchoring (pending-first-refresh hook).
        self._live_echo_text = user_text or None
        self._live_conv_id = self.current_conversation_id()
        self._pending_first_refresh = True

        # Build an assistant-side container mirroring the final render.
        self._live_widget = QWidget()
        live_layout = QVBoxLayout(self._live_widget)
        live_layout.setContentsMargins(4, 2, 4, 2)

        # Render pending user message bubble (first item)
        if user_text:
            row = QWidget()
            row_layout = QHBoxLayout(row)
            row_layout.setContentsMargins(0, 0, 0, 0)
            row_layout.setSpacing(0)
            row_layout.addStretch(1)
            frame = QFrame()
            frame.setMaximumWidth(getattr(self, '_last_bubble_max_w', 300))
            frame.setStyleSheet(
                f"QFrame {{ background: {self._col_highlight}; border-radius: 12px; "
                f"color: {self._col_highlight_text}; padding: 8px 12px; }}"
            )
            frame_layout = QVBoxLayout(frame)
            frame_layout.setContentsMargins(0, 0, 0, 0)
            browser = TextBrowserSized()
            browser.setMarkdown(user_text)
            browser.setStyleSheet(
                "background: transparent; border: none; font-size: 11pt;"
            )
            frame_layout.addWidget(browser)
            row_layout.addWidget(frame)
            live_layout.insertWidget(0, row)

        # Assistant-side container (mirrors final render).
        assistant_container = QWidget()
        a_layout = QVBoxLayout(assistant_container)
        a_layout.setContentsMargins(4, 2, 4, 2)
        a_layout.setSpacing(2)

        # Muted "Assistant" caption label
        cap_label = QLabel("Assistant")
        cap_label.setStyleSheet(f"color: {self._col_muted}; font-size: 8pt;")
        cap_label.setAlignment(Qt.AlignmentFlag.AlignLeft)
        a_layout.addWidget(cap_label)

        # Bubble frame (same style as final assistant bubble).
        bubble_frame = QFrame()
        bubble_frame.setMaximumWidth(getattr(self, '_last_bubble_max_w', 300))
        bubble_frame.setStyleSheet(
            f"QFrame {{ background: {self._col_bubble}; border-radius: 12px; "
            f"color: {self._col_windowtext}; padding: 8px 12px; }}"
        )
        bubble_layout = QVBoxLayout(bubble_frame)
        bubble_layout.setContentsMargins(0, 0, 0, 0)
        bubble_layout.setSpacing(4)

        # Reasoning: collapsed header shows the latest line; expanding
        # reveals the full dim italic text. Deltas accumulate across the
        # turn (events are per-SSE-chunk deltas, not cumulative text).
        self._stream_reasoning_text = ""
        self._live_reasoning_toggle = QToolButton()
        self._live_reasoning_toggle.setCheckable(True)
        self._live_reasoning_toggle.setChecked(False)
        self._live_reasoning_toggle.setToolButtonStyle(
            Qt.ToolButtonStyle.ToolButtonTextBesideIcon
        )
        self._live_reasoning_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self._live_reasoning_toggle.setStyleSheet(
            f"QToolButton {{ background: transparent; border: none; "
            f"color: {self._col_muted}; font-style: italic; "
            f"font-size: 10pt; text-align: left; }}"
        )
        self._live_reasoning_toggle.setVisible(False)
        self._live_reasoning_toggle.toggled.connect(self._on_reasoning_toggled)
        bubble_layout.addWidget(self._live_reasoning_toggle)

        self._live_reasoning_body = QTextBrowser()
        self._live_reasoning_body.setReadOnly(True)
        self._live_reasoning_body.setMaximumHeight(180)
        self._live_reasoning_body.setStyleSheet(
            f"background: transparent; border: none; font-size: 10pt; "
            f"font-style: italic; color: {self._col_dim};"
        )
        self._live_reasoning_body.setVisible(False)
        bubble_layout.addWidget(self._live_reasoning_body)

        # Main text browser (replaces _live_browser).
        self._live_text_browser = TextBrowserSized()
        self._live_text_browser.setStyleSheet(
            "background: transparent; border: none; font-size: 11pt;"
        )
        bubble_layout.addWidget(self._live_text_browser)

        # Tool activity card (replaces _live_tools_layout).
        self._live_tools_card = ToolActivityCard(self._tool_card_colors())
        bubble_layout.addWidget(self._live_tools_card)

        a_layout.addWidget(bubble_frame)

        # Trailing stretch at the container level.
        a_layout.addStretch()

        # Insert assistant container + live widget before layout stretch.
        live_layout.addWidget(assistant_container)
        live_layout.addStretch(1)

        # Register the live bubble frame for width tracking.
        self._live_bubble_frame = bubble_frame
        self._bubble_wrappers.append(self._live_bubble_frame)

        # Insert after the last message widget (before stretch).
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, self._live_widget
        )
        self._scroll_to_bottom()

    def stream_token(self, text: str) -> None:
        '''Accumulate token text into the live browser.'''
        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

        if self._live_text_browser is None:
            return
        self._stream_text += text
        self._live_text_browser.setMarkdown(self._stream_text)

    def _on_reasoning_toggled(self, checked: bool) -> None:
        '''Expand/collapse the reasoning body and flip the arrow.'''
        if self._live_reasoning_toggle is not None:
            self._live_reasoning_toggle.setArrowType(
                Qt.ArrowType.DownArrow if checked else Qt.ArrowType.RightArrow
            )
        if self._live_reasoning_body is not None:
            self._live_reasoning_body.setVisible(checked)

    def stream_reasoning(self, text: str) -> None:
        '''Accumulate one reasoning delta and refresh the collapsed line.

        Args:
            text: New reasoning chunk (a delta, not the full text).
        '''
        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

        if self._live_reasoning_toggle is None or self._live_reasoning_body is None:
            return
        self._stream_reasoning_text += text
        stripped = self._stream_reasoning_text.strip()
        if not stripped:
            return
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        current = lines[-1] if lines else ""
        metrics = self._live_reasoning_toggle.fontMetrics()
        self._live_reasoning_toggle.setText(
            metrics.elidedText(current, Qt.TextElideMode.ElideRight, 280)
        )
        self._live_reasoning_body.setPlainText(stripped)
        self._live_reasoning_toggle.setVisible(True)

    def stream_tool_start(self, call_id: str, name: str, arguments: object) -> None:
        '''Add a tool-start line to the live tools card.'''
        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

        if self._live_tools_card is None:
            return
        self._live_tools_card.add_pending_call(call_id, name, arguments)

    def stream_tool_result(
        self,
        call_id: str,
        name: str,
        content: str,
        is_error: bool,
        images: list,
    ) -> None:
        '''Replace the matching tool_start with a result indicator.

        Also decodes event ``images`` (``[(mime, b64), ...]``) into the
        preview cache so a later :meth:`refresh` can show them.
        '''
        # Cache images FIRST (same as before).
        raws: list[bytes] = []
        for _mime, data_b64 in images or []:
            try:
                raws.append(base64.b64decode(data_b64))
            except Exception:  # noqa: BLE001 - a bad image must not break the chat
                pass
        if raws:
            self._image_cache[call_id] = raws

        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

        if self._live_tools_card is None:
            return
        self._live_tools_card.finish_call(
            call_id, name, content, is_error, self._image_cache.get(call_id, [])
        )

    def stream_end(self) -> None:
        '''Remove the live widget entirely and scroll to bottom.'''
        if self._live_widget is not None:
            # Remove from bubble_wrappers by identity so width tracking stops.
            if (
                self._live_bubble_frame is not None
                and self._live_bubble_frame in self._bubble_wrappers
            ):
                self._bubble_wrappers.remove(self._live_bubble_frame)
            self._live_widget.setParent(None)
            self._live_widget.deleteLater()
            self._live_widget = None
        self._live_tools_card = None
        self._live_text_browser = None
        self._live_echo_text = None
        self._live_conv_id = None
        self._live_bubble_frame = None
        self._pending_first_refresh = False
        self._scroll_to_bottom()

    def live_text(self) -> str:
        '''Return the concatenated streamed assistant text so far.'''
        return self._stream_text

    # ------------------------------------------------------ colors helper

    def _tool_card_colors(self) -> dict[str, str]:
        '''Build the 8-key colors dict for ToolActivityCard instances.'''
        return {
            "window": self._col_window,
            "base": self._col_base,
            "mid": self._col_mid,
            "windowtext": self._col_windowtext,
            "text": self._col_text,
            "muted": self._col_muted,
            "success": self._col_success,
            "error": self._col_error,
        }

    # --------------------------------------------------------- message refresh

    def _refresh_messages(self) -> None:
        '''Rebuild message widgets from the active conversation.'''
        cid = self.current_conversation_id()

        # Hide live widget when it belongs to another conversation (or no cid).
        if self._live_widget is not None and self._live_conv_id != cid:
            self._live_widget.setVisible(False)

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

        # Live-widget discipline: hide if live belongs to another conv, or
        # if the last message matches the echo text (live bubble represents it).
        if self._live_widget is not None and self._live_conv_id != cid:
            self._live_widget.setVisible(False)
        elif self._live_widget is not None and messages and messages[-1].role == "user":
            last_msg = messages[-1]
            last_text = next(
                (p.get("text", "") for p in last_msg.parts if p.get("type") == "text"),
                "",
            )
            if last_text == self._live_echo_text:
                # Render all messages EXCEPT the last one (live echo bubble).
                render_msgs = messages[:-1]
            else:
                render_msgs = messages
        else:
            render_msgs = messages

        self._hint_label.setVisible(False)
        self._clear_message_widgets()
        self._busy_sensitive = []
        self._bubble_wrappers.clear()

        # Re-attach the live bubble frame so width tracking works mid-stream.
        if self._live_bubble_frame is not None:
            self._bubble_wrappers.append(self._live_bubble_frame)

        # Pre-pass: build call_id -> result mapping and claimed set.
        results_by_call_id: dict[str, dict] = {}
        claimed_call_ids: set[str] = set()
        for msg in messages:
            if msg.role == "tool":
                for part in msg.parts:
                    if part.get("type") == "tool_result":
                        cid_key = part.get("call_id", "")
                        if cid_key:
                            results_by_call_id.setdefault(cid_key, part)
            elif msg.role == "assistant":
                for part in msg.parts:
                    if part.get("type") == "tool_call":
                        claimed_call_ids.add(part.get("call_id", ""))

        for msg in render_msgs:
            # Skip tool messages whose call_id was claimed (merged into assistant).
            if msg.role == "tool":
                first_result = next(
                    (p for p in msg.parts if p.get("type") == "tool_result"),
                    None,
                )
                if first_result and first_result.get("call_id", "") in claimed_call_ids:
                    continue

            # Recompute anchor per iteration so each insertWidget lands before
            # the live widget (which shifts right after every insertion).
            if self._live_widget is not None and not self._live_widget.isHidden():
                insert_idx = self.messages_layout.indexOf(self._live_widget)
            else:
                insert_idx = self.messages_layout.count() - 1

            widget = self._render_message(msg, conv, results_by_call_id)
            self.messages_layout.insertWidget(insert_idx, widget)

        self._update_bubble_widths()
        self._scroll_to_bottom()

    def _clear_message_widgets(self) -> None:
        '''Remove all message widgets from the layout (keep hint + stretch).

        Iterates backwards: ``setParent(None)`` removes the layout item,
        which would shift the indices of a forward loop. Also skips the
        live widget so a mid-stream refresh never destroys it.
        '''
        for i in reversed(range(self.messages_layout.count())):
            item = self.messages_layout.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if (
                w is None
                or w is self._hint_label
                or w is self._hint_stretch
                or w is self._live_widget
            ):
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

    def _render_message(
        self,
        msg: ChatMessage,
        conv: Conversation,
        results_by_call_id: dict[str, dict] | None = None,
    ) -> QWidget:
        '''Render one message as a messenger-style bubble container.

        Args:
            msg: The chat message to render.
            conv: Parent conversation (for version info).
            results_by_call_id: Pre-pass mapping from call_id to tool_result
                parts (used by assistant messages to merge call+result).
        Returns:
            The widget.
        '''
        is_user = msg.role == "user"

        # Column: role caption, bubble row, action row (user only).
        container = QWidget()
        column = QVBoxLayout(container)
        column.setContentsMargins(0, 2, 0, 2)
        column.setSpacing(2)

        # Extra viewport height must not inflate message rows: Fixed keeps
        # each container at its natural content height (bubbles otherwise
        # stretch across the whole panel when the conversation is short).
        container.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        # Role caption (tiny label above bubble, aligned with it)
        role_label = QLabel(self._role_caption(msg.role))
        role_label.setStyleSheet(f"color: {self._col_muted}; font-size: 8pt;")
        role_label.setAlignment(
            Qt.AlignmentFlag.AlignRight if is_user else Qt.AlignmentFlag.AlignLeft
        )
        column.addWidget(role_label)

        # Bubble frame
        bubble_bg = self._col_highlight if is_user else self._col_bubble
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
        if msg.role == "assistant" and results_by_call_id is not None:
            # Assistant: render text parts + ONE ToolActivityCard.
            tool_call_parts = [p for p in msg.parts if p.get("type") == "tool_call"]
            for part in msg.parts:
                ptype = part.get("type", "")
                if ptype == "text":
                    browser = TextBrowserSized()
                    browser.setMarkdown(part["text"])
                    browser.setStyleSheet(
                        "background: transparent; border: none; font-size: 11pt;"
                    )
                    bubble_layout.addWidget(browser)
            if tool_call_parts:
                card = ToolActivityCard(self._tool_card_colors())
                for p in tool_call_parts:
                    call_id = p.get("call_id", "")
                    name = p.get("name", "")
                    arguments = p.get("arguments", {})
                    card.add_pending_call(call_id, name, arguments)
                    if call_id in results_by_call_id:
                        rp = results_by_call_id[call_id]
                        card.finish_call(
                            call_id,
                            name,
                            rp.get("content", ""),
                            rp.get("is_error", False),
                            self._image_cache.get(call_id, []),
                        )
                bubble_layout.addWidget(card)
            # Defensive legacy path: keep existing tool_result branch.
            for part in msg.parts:
                if part.get("type") == "tool_result":
                    legacy_card = self._render_tool_result_card(part, dark=True)
                    bubble_layout.addWidget(legacy_card)
        else:
            # Original loop for user messages and non-assistant roles.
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
                    legacy_card = self._render_tool_call_card(part, dark=True)
                    bubble_layout.addWidget(legacy_card)
                elif ptype == "tool_result":
                    legacy_card = self._render_tool_result_card(part, dark=True)
                    bubble_layout.addWidget(legacy_card)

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
                idx_label.setStyleSheet(f"color: {self._col_muted}; font-size: 9pt;")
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
                f"QToolButton {{ background: transparent; color: {self._col_muted}; "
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
            f"background: transparent; border: none; color: {self._col_windowtext}; }}"
        )

        body = QTextBrowser()
        body.setReadOnly(True)
        md_json = json.dumps(arguments, ensure_ascii=False, indent=2)
        body.setMarkdown("```json\n" + md_json + "\n```")
        body.setStyleSheet(
            f"background: {self._col_base}; border: none; font-size: 10pt; "
            f"font-family: monospace; color: {self._col_text};"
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

        header_color = self._col_success if not is_error else self._col_error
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
            f"font-family: monospace; color: {self._col_text};"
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
