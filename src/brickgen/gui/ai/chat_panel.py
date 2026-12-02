'''
File:   chat_panel.py
Brief:  AI chat sidebar panel: conversation list (history drawer), unified
        TurnCard message rendering, composer, streaming, and tool-confirmation
        banner.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.4.0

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

from PySide6.QtCore import Qt, QTimer, Signal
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

# Per-tool icon mapping — emoji / Symbol codepoints that render on
# Windows-first targets. Names match the registry in agent/tools.py.
_TOOL_ICONS: dict[str, str] = {
    # inspect
    "get_blocks": "\U0001F50D",
    "get_assembly": "\U0001F50D",
    "get_print_layout": "\U0001F50D",
    # block CRUD
    "add_block": "\u2795",
    "update_block": "\u270F",
    "remove_blocks": "\U0001F5D1",
    "set_shared_settings": "\U0001F6E0",
    # assembly
    "place_pieces": "\U0001F9E9",
    "move_piece": "\u21C4",
    "remove_pieces": "\u2716",
    "clear_assembly": "\U0001F9F9",
    # print layout
    "auto_place": "\u25A6",
    "set_beds": "\U0001F6CF",
    # scene
    "screenshot": "\U0001F4F7",
    "set_camera": "\U0001F3A5",
    "show_tab": "\U0001F5A5",
    # files
    "export_print": "\U0001F4E4",
    "save_project": "\U0001F4BE",
}


class _ToolRow:
    '''Internal state for one tool-call row inside a ToolActivityCard.'''

    __slots__ = (
        "header_btn",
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
        body_layout: QVBoxLayout,
        args_browser: QTextBrowser,
    ) -> None:
        self.header_btn = header_btn
        self.body_layout = body_layout
        self.args_browser = args_browser
        self.result_browser: Optional[QTextBrowser] = None
        self.image_labels: list[QLabel] = []
        self.call_id = ""
        self.name = ""
        self.status = "pending"  # pending | success | error


class ToolActivityCard(QWidget):
    '''Grouped, flat text rows for tool calls with per-tool icons.

    Each row is a plain checkable QToolButton (no frame) that toggles an
    expandable details body (args JSON + result + images). Used both by the
    final render and the live streaming area so that streaming looks identical
    to the final state.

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
        layout.setSpacing(2)

    # ---------------------------------------------------------- public API

    def add_pending_call(self, call_id: str, name: str, arguments: object) -> None:
        '''Append a pending tool-call row. No-op if call_id already present.'''
        if call_id in self._rows:
            return

        icon = _TOOL_ICONS.get(name, "\u2022")

        # Flat checkable button — no frame, text beside icon glyph.
        header_btn = QToolButton()
        header_btn.setCheckable(True)
        header_btn.setChecked(False)
        header_btn.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        header_btn.setText(f"{icon}  Running {name}\u2026")
        header_btn.setStyleSheet(
            f"QToolButton {{ text-align: left; font-size: 10pt; "
            f"background: transparent; border: none; "
            f"color: {self._colors['muted']}; }}"
            f"QToolButton:hover {{ color: {self._colors['text']}; }}"
        )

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
        args_browser.setMaximumHeight(120)
        body_layout.addWidget(args_browser)

        header_btn.toggled.connect(body_widget.setVisible)
        body_widget.setVisible(False)

        layout = self.layout()
        assert layout is not None
        layout.addWidget(header_btn)
        layout.addWidget(body_widget)

        row = _ToolRow(header_btn, body_layout, args_browser)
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

        # Update button text and color based on outcome.
        icon = _TOOL_ICONS.get(name, "\u2022")
        if is_error:
            row.header_btn.setText(f"{icon}  {name} failed")
            row.header_btn.setStyleSheet(
                f"QToolButton {{ text-align: left; font-size: 10pt; "
                f"background: transparent; border: none; "
                f"color: {self._colors['error']}; }}"
                f"QToolButton:hover {{ color: {self._colors['error']}; }}"
            )
        else:
            row.header_btn.setText(f"{icon}  Ran {name}")
            row.header_btn.setStyleSheet(
                f"QToolButton {{ text-align: left; font-size: 10pt; "
                f"background: transparent; border: none; "
                f"color: {self._colors['muted']}; }}"
                f"QToolButton:hover {{ color: {self._colors['text']}; }}"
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
        result_browser.setMaximumHeight(160)
        row.body_layout.addWidget(result_browser)
        row.result_browser = result_browser

        # Image labels (scaled down to at most 256 px width)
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


class TurnCard(QWidget):
    '''One assistant turn == one message card.

    Contains, in fixed order: (slot 0) reasoning spoiler, (slot 1) markdown
    text, (slot 2) tool rows. Any subset may be present. Filled either
    incrementally during streaming or in one shot from persisted message parts.

    Signals:
        relayout_requested(): Emit after layout-changing mutations so the
            parent ChatPanel can force a layout activation pass.
    '''

    relayout_requested = Signal()

    def __init__(
        self,
        colors: dict[str, str],
        caption: str,
        parent: QWidget | None = None,
    ) -> None:  # noqa: A002
        super().__init__(parent)
        self._colors = colors
        self._slot_widgets: dict[int, QWidget] = {}
        self._reasoning_text = ""
        self._text_md = ""
        self._tool_count = 0

        self._reasoning_toggle: Optional[QToolButton] = None
        self._reasoning_body: Optional[QTextBrowser] = None
        self._text_browser: Optional[TextBrowserSized] = None
        self._tool_card: Optional[ToolActivityCard] = None

        # Internal book-tracking attributes (set by _render_message).
        self._msg_id: str = ""  # noqa: SLF001
        self._busy_sensitive: list[QWidget] = []  # noqa: SLF001

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 2, 0, 2)
        layout.setSpacing(2)

        self.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        # Caption
        cap = QLabel(caption)
        cap.setStyleSheet(f"color: {colors['muted']}; font-size: 8pt;")
        cap.setAlignment(Qt.AlignmentFlag.AlignLeft)
        layout.addWidget(cap)

        # Bubble frame
        self.bubble_frame = QFrame()
        self.bubble_frame.setStyleSheet(
            f"QFrame {{ background: {colors['bubble']}; "
            f"border-radius: 12px; color: {colors['windowtext']}; "
            f"padding: 8px 12px; }}"
        )
        bubble_layout = QVBoxLayout(self.bubble_frame)
        bubble_layout.setContentsMargins(0, 0, 0, 0)
        bubble_layout.setSpacing(4)

        layout.addWidget(self.bubble_frame)

    # --------------------------------------------------------------- helpers

    def _insert_slot(self, slot: int, widget: QWidget) -> None:
        '''Insert a lazily created sub-widget at its fixed position.'''
        idx = sum(1 for s in self._slot_widgets if s < slot)
        bubble_layout = self.bubble_frame.layout()
        assert bubble_layout is not None
        from PySide6.QtWidgets import QVBoxLayout

        vlayout = bubble_layout
        assert isinstance(vlayout, QVBoxLayout)
        vlayout.insertWidget(idx, widget)
        self._slot_widgets[slot] = widget

    # ---------------------------------------------------------- reasoning

    def _ensure_reasoning(self) -> None:
        '''Lazily create the reasoning spoiler widgets (slot 0).'''
        if self._reasoning_toggle is not None:
            return

        toggle = QToolButton()
        toggle.setCheckable(True)
        toggle.setChecked(False)
        toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        toggle.setArrowType(Qt.ArrowType.RightArrow)
        toggle.setStyleSheet(
            f"QToolButton {{ background: transparent; border: none; "
            f"color: {self._colors['muted']}; font-style: italic; "
            f"font-size: 10pt; text-align: left; }}"
        )
        toggle.setVisible(False)

        body = QTextBrowser()
        body.setReadOnly(True)
        body.setMaximumHeight(180)
        body.setStyleSheet(
            f"background: transparent; border: none; font-size: 10pt; "
            f"font-style: italic; color: {self._colors['dim']};"
        )
        body.setVisible(False)

        def _on_toggle(checked: bool) -> None:
            body.setVisible(checked)
            self.relayout_requested.emit()

        toggle.toggled.connect(_on_toggle)

        self._reasoning_toggle = toggle
        self._reasoning_body = body
        self._insert_slot(0, toggle)
        self._insert_slot(1, body)

    def _set_reasoning(self, full: str) -> None:
        '''Refresh reasoning display from stripped full text.'''
        self._ensure_reasoning()
        assert self._reasoning_toggle is not None
        assert self._reasoning_body is not None
        stripped = full.strip()
        if not stripped:
            return
        lines = [ln.strip() for ln in stripped.splitlines() if ln.strip()]
        current = lines[-1] if lines else ""
        metrics = self._reasoning_toggle.fontMetrics()
        elided = metrics.elidedText(
            current, Qt.TextElideMode.ElideRight, 280
        )
        self._reasoning_toggle.setText(elided)
        self._reasoning_body.setPlainText(full)
        self._reasoning_toggle.setVisible(True)

    def add_reasoning(self, delta: str) -> None:
        '''Accumulate one reasoning delta and refresh the collapsed line.'''
        self._reasoning_text += delta
        self._set_reasoning(self._reasoning_text)

    def set_reasoning_text(self, full: str) -> None:
        '''Bulk-set the reasoning text (refresh path).'''
        self._reasoning_text = full
        self._set_reasoning(full)

    # --------------------------------------------------------------- text

    def _ensure_text(self) -> None:
        '''Lazily create the markdown text browser (slot 2).'''
        if self._text_browser is not None:
            return
        browser = TextBrowserSized()
        browser.setStyleSheet(
            "background: transparent; border: none; font-size: 11pt;"
        )
        self._text_browser = browser
        self._insert_slot(2, browser)

    def append_text(self, delta: str) -> None:
        '''Accumulate streamed markdown and re-render the text browser.'''
        self._ensure_text()
        assert self._text_browser is not None
        self._text_md += delta
        self._text_browser.setMarkdown(self._text_md)

    def set_text_md(self, full: str) -> None:
        '''Bulk-set markdown (refresh path).'''
        self._ensure_text()
        assert self._text_browser is not None
        self._text_md = full
        self._text_browser.setMarkdown(full)

    # -------------------------------------------------------------- tools

    def _ensure_tools(self) -> None:
        '''Lazily create the tool activity card (slot 3).'''
        if self._tool_card is not None:
            return
        card = ToolActivityCard(self._colors)
        self._tool_card = card
        self._insert_slot(3, card)

    def add_tool_call(self, call_id: str, name: str, arguments: object) -> None:
        '''Append a pending tool row.'''
        self._ensure_tools()
        assert self._tool_card is not None
        self._tool_count += 1
        self._tool_card.add_pending_call(call_id, name, arguments)

    def finish_tool_call(
        self,
        call_id: str,
        name: str,
        content: str,
        is_error: bool,
        image_raws: list[bytes],
    ) -> None:
        '''Finish a tool row with status, result body, and images.'''
        self._ensure_tools()
        assert self._tool_card is not None
        self._tool_card.finish_call(call_id, name, content, is_error, image_raws)

    # ---------------------------------------------------------- bulk populate

    def populate(
        self,
        parts: list[dict],
        results_by_call_id: dict[str, dict],
        image_cache: dict[str, list[bytes]] | None = None,
    ) -> None:
        '''Fill the card from persisted ChatMessage parts.

        Order of sub-widgets is fixed: reasoning, text, tools — regardless of
        part order. ``tool_result`` parts (orphan display) render as finished
        rows.
        '''
        for part in parts:
            ptype = part.get("type", "")
            if ptype == "reasoning":
                self.set_reasoning_text(str(part.get("text", "")))
            elif ptype == "text":
                self.append_text(str(part.get("text", "")))
            elif ptype == "tool_call":
                call_id = part.get("call_id", "")
                name = part.get("name", "")
                arguments = part.get("arguments", {})
                self.add_tool_call(call_id, name, arguments)
                if call_id in results_by_call_id:
                    rp = results_by_call_id[call_id]
                    imgs = image_cache.get(call_id, []) if image_cache else []
                    self.finish_tool_call(
                        call_id, name, rp.get("content", ""),
                        rp.get("is_error", False), imgs,
                    )
            elif ptype == "tool_result":
                call_id = part.get("call_id", "")
                name = part.get("name", "")
                self.add_tool_call(call_id, name, {})
                imgs = image_cache.get(call_id, []) if image_cache else []
                self.finish_tool_call(
                    call_id, name, part.get("content", ""),
                    part.get("is_error", False), imgs,
                )

    # --------------------------------------------------------------- query

    def has_content(self) -> bool:
        '''True when any reasoning, text, or tool row exists.'''
        return bool(
            self._reasoning_text.strip()
            or self._text_md.strip()
            or self._tool_count
        )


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
        self._live_group: Optional[QWidget] = None
        self._current_card: Optional[TurnCard] = None
        self._live_active: bool = False
        self._turn_user_msg_id: Optional[str] = None
        self._live_conv_id: Optional[str] = None
        self._pending_first_refresh: bool = False
        self._busy_sensitive: list[QWidget] = []
        self._confirm_request_id: Optional[str] = None
        self._bubble_wrappers: list[QWidget] = []
        self._relayout_pending = False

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
        # Stretch factor 1 so the empty-state hint stays roughly vertically
        # centered when it is the only content. When messages exist the hint
        # is hidden, so this never steals space from them.
        self.messages_layout.insertWidget(0, self._hint_label, 1)

        # Hidden stretch placeholder at end of messages layout
        self._hint_stretch = QWidget()
        self._hint_stretch.setFixedHeight(4)
        self.messages_layout.addWidget(self._hint_stretch)

        # Trailing stretch: absorbs surplus viewport height so the layout never
        # inflates Fixed-height message widgets (group/cards) when few messages
        # are shown. Without it QBoxLayout stretches even Fixed items.
        self.messages_layout.addStretch(1)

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
                self.refresh()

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
        self._consume_pending_refresh()
        self._record_turn_start()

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

    # --------------------------------------------------- streaming helpers

    def _consume_pending_refresh(self) -> None:
        '''One-shot refresh once the service persisted the turn's user message.'''
        if self._pending_first_refresh:
            self._pending_first_refresh = False
            self._refresh_messages()

    def _record_turn_start(self) -> None:
        '''Remember the user message that opened the live turn.

        Messages from it onward are represented by the live cards, so a
        mid-turn refresh must not render them a second time.
        '''
        if self._turn_user_msg_id is not None or self._live_conv_id is None:
            return
        conv = self._book.conversation(self._live_conv_id) if self._book else None
        messages = conv.active_messages() if conv else []
        if messages and messages[-1].role == "user":
            self._turn_user_msg_id = messages[-1].id

    # ------------------------------------------------------ streaming area

    def stream_reset(self, user_text: str = "") -> None:
        '''Begin a live turn: reset streaming state; widgets follow events.

        ``user_text`` is accepted for call compatibility and ignored: the user
        bubble is rendered from the book at the first event, with action buttons.
        '''
        del user_text
        self._dissolve_live_group()
        self._hint_label.setVisible(False)
        self._live_conv_id = self.current_conversation_id()
        self._live_active = True
        self._current_card = None
        self._turn_user_msg_id = None
        self._pending_first_refresh = True

    def stream_assistant_start(self) -> None:
        '''A new assistant message begins: open a fresh TurnCard.'''
        self._record_turn_start()
        self._consume_pending_refresh()
        group = self._ensure_live_group()
        self._current_card = TurnCard(self._tool_card_colors(), "Assistant")
        self._current_card.bubble_frame.setMaximumWidth(
            getattr(self, '_last_bubble_max_w', 300)
        )
        self._bubble_wrappers.append(self._current_card.bubble_frame)
        self._current_card.relayout_requested.connect(self._schedule_relayout)
        inner = group.layout()
        assert inner is not None
        inner.addWidget(self._current_card)
        self._scroll_to_bottom()
        self._schedule_relayout()

    def stream_token(self, text: str) -> None:
        '''Accumulate token text into the current card.'''
        self._record_turn_start()
        self._consume_pending_refresh()
        if self._current_card is None:
            self.stream_assistant_start()
        assert self._current_card is not None
        self._current_card.append_text(text)
        self._schedule_relayout()

    def stream_reasoning(self, text: str) -> None:
        '''Accumulate one reasoning delta and refresh the collapsed line.'''
        self._record_turn_start()
        self._consume_pending_refresh()
        if self._current_card is None:
            self.stream_assistant_start()
        assert self._current_card is not None
        self._current_card.add_reasoning(text)
        self._schedule_relayout()

    def stream_tool_start(
        self, call_id: str, name: str, arguments: object
    ) -> None:
        '''Add a pending tool-call row to the current card.'''
        self._record_turn_start()
        self._consume_pending_refresh()
        if self._current_card is None:
            self.stream_assistant_start()
        assert self._current_card is not None
        self._current_card.add_tool_call(call_id, name, arguments)
        self._schedule_relayout()

    def stream_tool_result(
        self,
        call_id: str,
        name: str,
        content: str,
        is_error: bool,
        images: list,
    ) -> None:
        '''Finish a tool row with status, result body, and images.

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

        self._record_turn_start()
        self._consume_pending_refresh()
        if self._current_card is None:
            self.stream_assistant_start()
        assert self._current_card is not None
        self._current_card.finish_tool_call(
            call_id, name, content, is_error, self._image_cache.get(call_id, [])
        )
        self._schedule_relayout()

    def _ensure_live_group(self) -> QWidget:
        '''Create the live-turn container on first use (before the stretch).'''
        if self._live_group is not None:
            return self._live_group
        group = QWidget()
        group.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)
        inner = QVBoxLayout(group)
        inner.setContentsMargins(0, 0, 0, 0)
        inner.setSpacing(8)
        self._live_group = group
        self.messages_layout.insertWidget(
            self.messages_layout.count() - 1, group
        )
        return group

    def _dissolve_live_group(self) -> None:
        '''Fold live cards into the ordinary message list (no re-render).

        The cards already match the persisted book, so they simply become
        regular widgets; a later refresh swaps them for book-built equivalents.
        '''
        self._current_card = None
        if self._live_group is None:
            return
        group = self._live_group
        inner = group.layout()
        idx = self.messages_layout.indexOf(group)
        if inner is not None:
            while inner.count() > 0:
                item = inner.takeAt(0)
                widget = item.widget() if item is not None else None
                if widget is None:
                    continue
                self.messages_layout.insertWidget(idx, widget)
                idx += 1
        group.setParent(None)
        group.deleteLater()
        self._live_group = None

    def stream_end(self) -> None:
        '''Close the live turn; cards stay on screen (no re-render).'''
        card = self._current_card
        if card is not None and not card.has_content():
            if card.bubble_frame in self._bubble_wrappers:
                self._bubble_wrappers.remove(card.bubble_frame)
            card.setParent(None)
            card.deleteLater()
        self._dissolve_live_group()
        self._live_active = False
        self._live_conv_id = None
        self._turn_user_msg_id = None
        self._pending_first_refresh = False
        self._scroll_to_bottom()
        self._schedule_relayout()

    # ------------------------------------------------------ colors helper

    def _tool_card_colors(self) -> dict[str, str]:
        '''Build the 10-key colors dict for ToolActivityCard/TurnCard.'''
        return {
            "window": self._col_window,
            "base": self._col_base,
            "mid": self._col_mid,
            "windowtext": self._col_windowtext,
            "text": self._col_text,
            "muted": self._col_muted,
            "success": self._col_success,
            "error": self._col_error,
            "bubble": self._col_bubble,
            "dim": self._col_dim,
        }

    # --------------------------------------------------------- message refresh

    def _refresh_messages(self) -> None:
        '''Rebuild message widgets from the active conversation.'''
        cid = self.current_conversation_id()

        # Show/hide live group depending on whether its conversation matches.
        if self._live_group is not None:
            if self._live_conv_id == cid:
                self._live_group.setVisible(True)
            else:
                self._live_group.setVisible(False)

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

        # While a live turn is open for this conversation, its messages (from the
        # turn's user message onward) are represented by the live cards.
        if (
            self._live_active
            and self._live_conv_id == cid
        ):
            if self._turn_user_msg_id is not None:
                turn_idx = next(
                    (
                        i
                        for i, m in enumerate(messages)
                        if m.id == self._turn_user_msg_id
                    ),
                    None,
                )
                # Include the turn's user message so it renders when switching
                # back to this conversation after a switch-away. The fallback
                # below prevents duplicates when the widget already exists.
                render_msgs = (
                    messages[: turn_idx + 1]
                    if turn_idx is not None
                    else messages
                )
            else:
                # First refresh during streaming: find the last user message.
                # Only render messages up to and including it (the rest will be
                # in live cards).
                last_user_idx = None
                for i, m in enumerate(messages):
                    if m.role == "user":
                        last_user_idx = i
                if last_user_idx is not None:
                    render_msgs = messages[: last_user_idx + 1]
                else:
                    render_msgs = []
        else:
            render_msgs = messages

        self._hint_label.setVisible(False)
        self._clear_message_widgets()
        self._busy_sensitive = []
        # Re-collect busy-sensitive buttons from any kept pre-turn widgets.
        for i in range(self.messages_layout.count()):
            item = self.messages_layout.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if w is not None:
                self._busy_sensitive.extend(getattr(w, '_busy_sensitive', []))
        self._bubble_wrappers.clear()

        # Re-register live cards' frames for width tracking.
        if (
            self._live_group is not None
            and not self._live_group.isHidden()
        ):
            inner = self._live_group.layout()
            if inner is not None:
                for i in range(inner.count()):
                    item = inner.itemAt(i)
                    w = item.widget() if item is not None else None
                    if isinstance(w, TurnCard):
                        self._bubble_wrappers.append(w.bubble_frame)

        # Pre-pass: build call_id -> result mapping and claimed set.
        results_by_call_id: dict[str, dict] = {}
        claimed_call_ids: set[str] = set()
        for msg in messages:
            if msg.role == "tool":
                for part in msg.parts:
                    if part.get("type") == "tool_result":
                        key = part.get("call_id", "")
                        if key:
                            results_by_call_id.setdefault(key, part)
            elif msg.role == "assistant":
                for part in msg.parts:
                    if part.get("type") == "tool_call":
                        claimed_call_ids.add(part.get("call_id", ""))

        # Recompute anchor per iteration so each insertWidget lands before
        # the live group (which shifts right after every insertion).
        if self._live_group is not None and not self._live_group.isHidden():
            insert_idx = self.messages_layout.indexOf(self._live_group)
        else:
            insert_idx = self.messages_layout.count() - 1

        for msg in render_msgs:
            # Skip tool messages whose call_id was claimed (merged into assistant).
            if msg.role == "tool":
                first_result = next(
                    (p for p in msg.parts if p.get("type") == "tool_result"),
                    None,
                )
                if first_result and first_result.get("call_id", "") in claimed_call_ids:
                    continue

            # Skip if a widget for this message already exists (prevents
            # duplicates when the turn user message is re-rendered after a
            # switch-away).
            has_widget = any(
                (
                    item.widget()
                    and getattr(item.widget(), "_msg_id", None) == msg.id
                )
                for i in range(self.messages_layout.count())
                if (item := self.messages_layout.itemAt(i)) is not None
            )
            if has_widget:
                continue

            widget = self._render_message(msg, conv, results_by_call_id)
            self.messages_layout.insertWidget(insert_idx, widget)
            insert_idx += 1

        self._update_bubble_widths()
        for widget in self._busy_sensitive:
            widget.setEnabled(not self._busy)
        self._scroll_to_bottom()
        self._schedule_relayout()

    def _clear_message_widgets(self) -> None:
        '''Remove all message widgets from the layout (keep hint + stretch).

        Iterates backwards: ``setParent(None)`` removes the layout item,
        which would shift the indices of a forward loop. Also skips the
        live group so a mid-stream refresh never destroys it.  Pre-turn
        message widgets (identified by ``_msg_id``) are kept intact.
        '''
        keep_ids: set[str] = set()
        if (
            self._live_active
            and self._turn_user_msg_id is not None
            and self._book is not None
            and self._live_conv_id == self.current_conversation_id()
        ):
            cid = self.current_conversation_id()
            conv = self._book.conversation(cid) if cid else None
            if conv:
                messages = conv.active_messages()
                turn_idx = next(
                    (
                        i
                        for i, m in enumerate(messages)
                        if m.id == self._turn_user_msg_id
                    ),
                    None,
                )
                if turn_idx is not None:
                    keep_ids.update(m.id for m in messages[: turn_idx + 1])

        for i in reversed(range(self.messages_layout.count())):
            item = self.messages_layout.itemAt(i)
            if item is None:
                continue
            w = item.widget()
            if (
                w is None
                or w is self._hint_label
                or w is self._hint_stretch
                or w is self._live_group
            ):
                continue
            # Keep pre-turn message widgets so they survive mid-stream refresh.
            if getattr(w, '_msg_id', None) in keep_ids:
                continue
            w.setParent(None)
            w.deleteLater()

    def _schedule_relayout(self) -> None:
        '''Force one real message-layout pass on the next loop turn.

        QTextBrowser height changes that land during layout activation are
        swallowed by Qt's re-entrancy guard, leaving stale cached allocations
        in the ancestor layouts (bubbles and the live group stay inflated).
        Only ``invalidate()`` on a deferred pass heals them: the posted
        LayoutRequest then re-runs the whole chain — a direct ``activate()``
        is a no-op while the layout still considers itself activated.
        '''
        if self._relayout_pending:
            return
        self._relayout_pending = True
        QTimer.singleShot(0, self._do_relayout)

    def _do_relayout(self) -> None:
        self._relayout_pending = False
        if not self.isVisible():
            return
        self._update_bubble_widths()
        self.messages_layout.invalidate()
        # The real re-layout happens when the posted LayoutRequest is
        # handled; scroll afterwards, once the scrollbar maximum is fresh.
        QTimer.singleShot(0, self._scroll_to_bottom)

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
        if msg.role == "assistant":
            card = TurnCard(self._tool_card_colors(), self._role_caption(msg.role))
            card.bubble_frame.setMaximumWidth(
                getattr(self, '_last_bubble_max_w', 300)
            )
            self._bubble_wrappers.append(card.bubble_frame)
            card.relayout_requested.connect(self._schedule_relayout)
            card.populate(msg.parts, results_by_call_id or {}, self._image_cache)
            card._msg_id = msg.id  # noqa: SLF001
            return card

        if msg.role == "tool":
            card = TurnCard(self._tool_card_colors(), self._role_caption("tool"))
            card.bubble_frame.setMaximumWidth(
                getattr(self, '_last_bubble_max_w', 300)
            )
            self._bubble_wrappers.append(card.bubble_frame)
            card.relayout_requested.connect(self._schedule_relayout)
            card.populate(msg.parts, {}, self._image_cache)
            card._msg_id = msg.id  # noqa: SLF001
            return card

        # User message: caption "You", right-aligned bubble with TextBrowserSized
        # text parts, version/edit/retry row.
        container = QWidget()
        column = QVBoxLayout(container)
        column.setContentsMargins(0, 2, 0, 2)
        column.setSpacing(2)

        container.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Fixed)

        role_label = QLabel(self._role_caption(msg.role))
        role_label.setStyleSheet(f"color: {self._col_muted}; font-size: 8pt;")
        role_label.setAlignment(Qt.AlignmentFlag.AlignRight)
        column.addWidget(role_label)

        bubble_frame = QFrame()
        bubble_frame.setMaximumWidth(getattr(self, '_last_bubble_max_w', 300))
        bubble_frame.setStyleSheet(
            f"QFrame {{ background: {self._col_highlight}; border-radius: 12px; "
            f"color: {self._col_highlight_text}; padding: 8px 12px; }}"
        )
        bubble_layout = QVBoxLayout(bubble_frame)
        bubble_layout.setContentsMargins(0, 0, 0, 0)
        bubble_layout.setSpacing(4)

        for part in msg.parts:
            if part.get("type") == "text":
                browser = TextBrowserSized()
                browser.setMarkdown(part["text"])
                browser.setStyleSheet(
                    "background: transparent; border: none; font-size: 11pt;"
                )
                bubble_layout.addWidget(browser)

        bubble_row = QHBoxLayout()
        bubble_row.setContentsMargins(0, 0, 0, 0)
        bubble_row.setSpacing(0)
        bubble_row.addStretch(1)
        bubble_row.addWidget(bubble_frame)
        column.addLayout(bubble_row)

        # User message action row under the bubble (hidden while busy)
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

        container._busy_sensitive = sensitive  # type: ignore[attr-defined]  # noqa: SLF001
        self._bubble_wrappers.append(bubble_frame)

        container._msg_id = msg.id  # type: ignore[attr-defined]  # noqa: SLF001
        return container

    def _role_caption(self, role: str) -> str:
        '''Return the display caption for a role.'''
        if role == "user":
            return "You"
        if role == "assistant":
            return "Assistant"
        return "Tool"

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
