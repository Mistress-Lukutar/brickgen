'''
File:   preferences_ai.py
Brief:  "AI" page of the preferences dialog: providers, models, limits.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import asyncio
import threading
from typing import Any, Optional

import httpx
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from brickgen.services.ai.llm import (
    AnthropicClient,
    GeminiClient,
    LLMError,
    OpenAiClient,
)
from brickgen.services.ai.llm.factory import LLM_HTTP_TIMEOUT
from brickgen.services.ai.llm.reasoning import (
    UI_BUDGET,
    UI_ENABLE_TOGGLE,
    UI_LEVELS,
    UI_OFF,
    UI_TOGGLE,
    effective_ui,
)
from brickgen.services.ai.llm.types import (
    PROTOCOL_DEFAULT_BASE_URLS,
    AiProtocol,
    ModelInfo,
)
from brickgen.services.ai.settings_models import (
    PROTOCOLS,
    AiModelInfo,
    AiProvider,
    AiSettings,
    default_base_url,
)

# Table columns of the model catalogue.
_COL_MODEL, _COL_TOOLS, _COL_VISION, _COL_CONTEXT, _COL_MAXOUT = range(5)

# Effort choices per effective reasoning UI style (None = provider default).
_EFFORT_CHOICES: dict[str, tuple[Optional[str], ...]] = {
    UI_LEVELS: (None, "minimal", "low", "medium", "high"),
    UI_TOGGLE: (None, "on", "off"),
    UI_ENABLE_TOGGLE: (None, "on", "off"),
    UI_BUDGET: (None, "off", "low", "medium", "high"),
    UI_OFF: (None,),
}

_EFFORT_LABELS: dict[Optional[str], str] = {
    None: "Provider default",
    "minimal": "Minimal",
    "low": "Low",
    "medium": "Medium",
    "high": "High",
    "on": "On",
    "off": "Off",
}


class AiSettingsPage(QWidget):
    '''Editor for ``AppSettings.ai`` shown on the preferences AI page.

    The page edits a working copy of the provider list; ``get_values``
    returns the resulting ``AiSettings`` dump (with ``chat_enabled``
    preserved — it is owned by the main window's View toggle, not here).
    '''

    fetch_finished = Signal(object)

    def __init__(self, ai: AiSettings, parent: QWidget | None = None) -> None:
        '''Build the page from the current AI settings.

        Args:
            ai: Current AI settings (kept for ``chat_enabled`` passthrough).
            parent: Optional parent widget.
        '''
        super().__init__(parent)
        self._source_ai = ai
        self._providers: list[dict[str, Any]] = [
            provider.model_dump() for provider in ai.providers
        ]
        self._active_provider_id = ai.active_provider_id
        self._active_model_id = ai.active_model_id
        self._loading = False
        self._fetch_thread: threading.Thread | None = None
        # (searchable text, group, widgets) rows for the search filter; a
        # group box stays visible while at least one of its rows matches.
        self._rows: list[tuple[str, QGroupBox, list[QWidget]]] = []

        layout = QVBoxLayout(self)

        # --- Provider group -------------------------------------------
        provider_group = QGroupBox("Provider")
        provider_layout = QVBoxLayout(provider_group)

        header_row = QHBoxLayout()
        self._provider_combo = QComboBox()
        self._provider_combo.currentIndexChanged.connect(self._on_provider_selected)
        header_row.addWidget(self._provider_combo, 1)
        self._add_btn = QPushButton("Add")
        self._add_btn.clicked.connect(self._on_add_provider)
        header_row.addWidget(self._add_btn)
        self._remove_btn = QPushButton("Remove")
        self._remove_btn.clicked.connect(self._on_remove_provider)
        header_row.addWidget(self._remove_btn)
        provider_layout.addLayout(header_row)

        form = QFormLayout()
        self._label = QLineEdit()
        self._label.editingFinished.connect(self._on_label_edited)
        form.addRow("Name", self._label)
        self._protocol = QComboBox()
        self._protocol.addItems(list(PROTOCOLS))
        self._protocol.currentIndexChanged.connect(self._on_protocol_changed)
        form.addRow("Protocol", self._protocol)
        self._base_url = QLineEdit()
        self._base_url.setPlaceholderText(default_base_url("openai_compatible"))
        self._base_url.editingFinished.connect(self._on_base_url_edited)
        form.addRow("Base URL", self._base_url)
        key_row = QHBoxLayout()
        self._key = QLineEdit()
        self._key.setEchoMode(QLineEdit.EchoMode.Password)
        self._key.editingFinished.connect(self._on_key_edited)
        key_row.addWidget(self._key, 1)
        self._key_toggle = QPushButton("Show")
        self._key_toggle.setCheckable(True)
        self._key_toggle.toggled.connect(self._on_key_toggle)
        key_row.addWidget(self._key_toggle)
        form.addRow("API key", key_row)
        provider_layout.addLayout(form)

        fetch_row = QHBoxLayout()
        self._fetch_btn = QPushButton("Fetch models")
        self._fetch_btn.clicked.connect(self._on_fetch)
        fetch_row.addWidget(self._fetch_btn)
        fetch_row.addStretch(1)
        provider_layout.addLayout(fetch_row)
        layout.addWidget(provider_group)

        # --- Model group ----------------------------------------------
        model_group = QGroupBox("Model")
        model_layout = QVBoxLayout(model_group)

        model_form = QFormLayout()
        self._active_model = QComboBox()
        self._active_model.currentIndexChanged.connect(self._on_active_model_changed)
        model_form.addRow("Active model", self._active_model)
        self._temperature = QDoubleSpinBox()
        self._temperature.setRange(0.0, 2.0)
        self._temperature.setSingleStep(0.05)
        self._temperature.setDecimals(2)
        self._temperature.setValue(ai.temperature)
        self._temperature.valueChanged.connect(self._on_temperature_changed)
        model_form.addRow("Temperature", self._temperature)
        self._reasoning = QComboBox()
        self._reasoning.currentIndexChanged.connect(self._on_reasoning_changed)
        model_form.addRow("Reasoning effort", self._reasoning)
        model_layout.addLayout(model_form)

        self._models = QTableWidget(0, 5)
        self._models.setHorizontalHeaderLabels(
            ["Model", "Tools", "Vision", "Context tokens", "Max output"]
        )
        self._models.horizontalHeader().setSectionResizeMode(
            _COL_MODEL, QHeaderView.ResizeMode.Stretch
        )
        self._models.verticalHeader().setVisible(False)
        self._models.setSelectionBehavior(
            QAbstractItemView.SelectionBehavior.SelectRows
        )
        self._models.itemChanged.connect(self._on_model_item_changed)
        model_layout.addWidget(self._models)
        layout.addWidget(model_group, 1)

        self.fetch_finished.connect(self._on_fetch_finished)

        # Search registry: rows referencing the widgets they hide. Row text
        # covers the labels plus common synonyms users may type.
        self._rows = [
            ("provider name", provider_group, [self._label]),
            ("provider protocol wire api", provider_group, [self._protocol]),
            ("provider base url endpoint address", provider_group, [self._base_url]),
            (
                "provider api key token secret credential",
                provider_group,
                [self._key, self._key_toggle],
            ),
            (
                "provider fetch models refresh catalogue download",
                provider_group,
                [self._fetch_btn],
            ),
            ("model active model selection", model_group, [self._active_model]),
            ("model temperature sampling", model_group, [self._temperature]),
            (
                "model reasoning effort thinking budget",
                model_group,
                [self._reasoning],
            ),
            (
                "model list tools vision context tokens max output limits",
                model_group,
                [self._models],
            ),
        ]

        self._reload_provider_combo(select_id=self._active_provider_id)

    # ------------------------------------------------------------- values

    def get_values(self) -> dict[str, Any]:
        '''Return the edited settings as an ``AiSettings`` dump.

        Returns:
            Dict accepted by ``AiSettings.model_validate``; the
            ``chat_enabled`` flag passes through unchanged.
        '''
        return {
            "chat_enabled": self._source_ai.chat_enabled,
            "providers": self._providers,
            "active_provider_id": self._active_provider_id,
            "active_model_id": self._active_model_id,
            "temperature": self._temperature.value(),
            "reasoning_effort": self._current_reasoning_value(),
        }

    # ---------------------------------------------------------- providers

    def _current_index(self) -> int:
        '''Return the working-list index of the selected provider.'''
        index = self._provider_combo.currentData()
        if not isinstance(index, int) or not (0 <= index < len(self._providers)):
            return -1
        return index

    def _current_provider(self) -> Optional[dict[str, Any]]:
        '''Return the selected provider dump (None when the list is empty).'''
        index = self._current_index()
        return self._providers[index] if index >= 0 else None

    def _reload_provider_combo(self, select_id: Optional[str] = None) -> None:
        '''Rebuild the provider combo from the working list.

        Args:
            select_id: Provider id to select (falls back to the first one).
        '''
        self._loading = True
        try:
            self._provider_combo.blockSignals(True)
            self._provider_combo.clear()
            for index, provider in enumerate(self._providers):
                self._provider_combo.addItem(provider["label"], index)
            wanted = select_id or self._active_provider_id
            select_at = 0
            if wanted:
                for index, provider in enumerate(self._providers):
                    if provider["id"] == wanted:
                        select_at = index
                        break
            if self._providers:
                self._provider_combo.setCurrentIndex(select_at)
        finally:
            self._provider_combo.blockSignals(False)
            self._loading = False
        if self._providers:
            self._load_provider_fields(self._current_index())
        else:
            self._clear_provider_fields()

    def _clear_provider_fields(self) -> None:
        '''Empty every editor when no provider exists.'''
        self._loading = True
        try:
            self._label.clear()
            self._protocol.setCurrentIndex(0)
            self._base_url.clear()
            self._key.clear()
            self._models.setRowCount(0)
            self._active_model.clear()
            self._reasoning.clear()
        finally:
            self._loading = False

    def _load_provider_fields(self, index: int) -> None:
        '''Push a provider's values into the editors.'''
        provider = self._providers[index]
        self._loading = True
        try:
            self._label.setText(provider["label"])
            self._protocol.setCurrentText(provider["protocol"])
            self._base_url.setText(provider["base_url"])
            self._key.setText(provider["api_key"])
            self._reload_models_table()
            self._reload_active_model_combo()
            self._reload_reasoning_combo()
        finally:
            self._loading = False

    def _on_provider_selected(self, _index: int) -> None:
        '''Load the fields of the newly selected provider.'''
        if self._loading:
            return
        index = self._current_index()
        if index >= 0:
            self._load_provider_fields(index)

    def _on_add_provider(self) -> None:
        '''Append a fresh provider and select it.'''
        provider = AiProvider(label="New provider")
        dump = provider.model_dump()
        dump["base_url"] = default_base_url(dump["protocol"])
        self._providers.append(dump)
        self._active_provider_id = dump["id"]
        self._active_model_id = None
        self._reload_provider_combo(select_id=dump["id"])
        self._label.setFocus()

    def _on_remove_provider(self) -> None:
        '''Delete the selected provider, fixing dangling active refs.'''
        index = self._current_index()
        if index < 0:
            return
        removed_id = self._providers[index]["id"]
        del self._providers[index]
        if self._active_provider_id == removed_id:
            self._active_provider_id = None
            self._active_model_id = None
        select_id = self._providers[0]["id"] if self._providers else None
        self._reload_provider_combo(select_id=select_id)

    def _on_label_edited(self) -> None:
        '''Store the edited provider label.'''
        provider = self._current_provider()
        index = self._current_index()
        if provider is None or self._loading:
            return
        provider["label"] = self._label.text().strip() or "Provider"
        # Refresh the combo text without re-triggering selection.
        self._provider_combo.setItemText(index, provider["label"])

    def _on_protocol_changed(self) -> None:
        '''Store the protocol; reset an empty/default base URL to match.'''
        provider = self._current_provider()
        if provider is None or self._loading:
            return
        protocol = self._protocol.currentText()
        provider["protocol"] = protocol
        if not provider["base_url"] or provider["base_url"] in (
            PROTOCOL_DEFAULT_BASE_URLS.values()
        ):
            provider["base_url"] = default_base_url(protocol)
            self._base_url.setText(provider["base_url"])
        self._reload_reasoning_combo()

    def _on_base_url_edited(self) -> None:
        '''Store the edited base URL.'''
        provider = self._current_provider()
        if provider is None or self._loading:
            return
        provider["base_url"] = self._base_url.text().strip()

    def _on_key_edited(self) -> None:
        '''Store the edited API key.'''
        provider = self._current_provider()
        if provider is None or self._loading:
            return
        provider["api_key"] = self._key.text().strip()

    def _on_key_toggle(self, checked: bool) -> None:
        '''Toggle the API-key echo mode (Show / Hide).'''
        self._key.setEchoMode(
            QLineEdit.EchoMode.Normal if checked else QLineEdit.EchoMode.Password
        )
        self._key_toggle.setText("Hide" if checked else "Show")

    # ------------------------------------------------------------- models

    def _reload_models_table(self) -> None:
        '''Rebuild the model table from the selected provider.'''
        provider = self._current_provider()
        self._loading = True
        try:
            self._models.setRowCount(0)
            if provider is None:
                return
            for row, model in enumerate(provider["models"]):
                self._models.insertRow(row)
                name_item = QTableWidgetItem(model["display_name"] or model["model_id"])
                name_item.setData(Qt.ItemDataRole.UserRole, model["model_id"])
                name_item.setFlags(name_item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self._models.setItem(row, _COL_MODEL, name_item)
                self._models.setItem(
                    row, _COL_TOOLS, self._make_flag_item(model["supports_tools"])
                )
                self._models.setItem(
                    row, _COL_VISION, self._make_flag_item(model["supports_vision"])
                )
                self._models.setItem(
                    row, _COL_CONTEXT, self._make_limit_item(model["context_tokens"])
                )
                self._models.setItem(
                    row, _COL_MAXOUT, self._make_limit_item(model["max_output_tokens"])
                )
        finally:
            self._loading = False

    @staticmethod
    def _make_flag_item(checked: bool) -> QTableWidgetItem:
        '''Build a checkable, non-editable table cell.'''
        item = QTableWidgetItem()
        item.setFlags(
            Qt.ItemFlag.ItemIsEnabled
            | Qt.ItemFlag.ItemIsSelectable
            | Qt.ItemFlag.ItemIsUserCheckable
        )
        item.setCheckState(
            Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked
        )
        return item

    @staticmethod
    def _make_limit_item(value: Optional[int]) -> QTableWidgetItem:
        '''Build an editable numeric cell (empty when the limit is unknown).'''
        return QTableWidgetItem("" if value is None else str(value))

    def _on_model_item_changed(self, item: QTableWidgetItem) -> None:
        '''Write table edits back into the provider's model catalogue.'''
        provider = self._current_provider()
        if provider is None or self._loading:
            return
        row = item.row()
        if not (0 <= row < len(provider["models"])):
            return
        model = provider["models"][row]
        column = item.column()
        if column in (_COL_TOOLS, _COL_VISION):
            key = "supports_tools" if column == _COL_TOOLS else "supports_vision"
            model[key] = item.checkState() == Qt.CheckState.Checked
        elif column in (_COL_CONTEXT, _COL_MAXOUT):
            key = "context_tokens" if column == _COL_CONTEXT else "max_output_tokens"
            text = item.text().strip()
            value: Optional[int] = None
            if text:
                try:
                    value = max(0, int(text))
                except ValueError:
                    value = None
            model[key] = value
            if value is not None and item.text() != str(value):
                self._loading = True
                try:
                    item.setText(str(value))
                finally:
                    self._loading = False
        self._reload_reasoning_combo()

    def _reload_active_model_combo(self) -> None:
        '''Rebuild the active-model combo from the provider catalogue.'''
        provider = self._current_provider()
        self._loading = True
        try:
            self._active_model.blockSignals(True)
            self._active_model.clear()
            if provider is not None:
                for model in provider["models"]:
                    label = model["display_name"] or model["model_id"]
                    self._active_model.addItem(label, model["model_id"])
                wanted = self._active_model_id
                if wanted:
                    at = self._active_model.findData(wanted)
                    if at >= 0:
                        self._active_model.setCurrentIndex(at)
        finally:
            self._active_model.blockSignals(False)
            self._loading = False

    def _on_active_model_changed(self, _index: int) -> None:
        '''Store the active model id and refresh the reasoning choices.'''
        if self._loading:
            return
        provider = self._current_provider()
        if provider is None:
            return
        self._active_model_id = self._active_model.currentData()
        self._active_provider_id = provider["id"]
        self._reload_reasoning_combo()

    def _on_temperature_changed(self, _value: float) -> None:
        '''Keep the edited temperature; persisted on accept via get_values().'''
        if self._loading:
            return
        provider = self._current_provider()
        if provider is not None:
            self._active_provider_id = provider["id"]

    def _reload_reasoning_combo(self) -> None:
        '''Rebuild the reasoning-effort choices for the active model.'''
        self._loading = True
        try:
            self._reasoning.blockSignals(True)
            self._reasoning.clear()
            provider = self._current_provider()
            if provider is None:
                return
            current = self._current_reasoning_value()
            model_id = self._active_model.currentData() or ""
            manual = self._active_model_manual_support()
            style = effective_ui(provider["protocol"], model_id, manual)
            for value in _EFFORT_CHOICES.get(style, (None,)):
                self._reasoning.addItem(_EFFORT_LABELS[value], value)
            at = self._reasoning.findData(current)
            self._reasoning.setCurrentIndex(at if at >= 0 else 0)
        finally:
            self._reasoning.blockSignals(False)
            self._loading = False

    def _active_model_manual_support(self) -> Optional[str]:
        '''Return the manual reasoning override of the active model.'''
        provider = self._current_provider()
        if provider is None:
            return None
        model_id = self._active_model.currentData()
        for model in provider["models"]:
            if model["model_id"] == model_id:
                return model.get("reasoning_support")
        return None

    def _current_reasoning_value(self) -> Optional[str]:
        '''Return the currently selected reasoning-effort value.'''
        if self._reasoning.count() == 0:
            return self._source_ai.reasoning_effort
        return self._reasoning.currentData()

    def _on_reasoning_changed(self, _index: int) -> None:
        '''Keep the combo value; persisted on accept via get_values().'''
        if self._loading:
            return
        provider = self._current_provider()
        if provider is not None:
            self._active_provider_id = provider["id"]

    # -------------------------------------------------------------- fetch

    def _on_fetch(self) -> None:
        '''Fetch the provider's model catalogue in a background thread.'''
        provider = self._current_provider()
        if provider is None:
            QMessageBox.information(self, "Fetch models", "Add a provider first.")
            return
        if self._fetch_thread is not None and self._fetch_thread.is_alive():
            return
        self._fetch_btn.setEnabled(False)
        self._fetch_btn.setText("Fetching…")
        self._fetch_thread = threading.Thread(
            target=self._fetch_worker,
            args=(
                provider["id"],
                provider["base_url"] or default_base_url(provider["protocol"]),
                provider["api_key"],
                provider["protocol"],
            ),
            daemon=True,
        )
        self._fetch_thread.start()

    def _fetch_worker(
        self, provider_id: str, base_url: str, api_key: str, protocol: str
    ) -> None:
        '''Fetch models off-thread; report via the fetch_finished signal.

        A dedicated httpx client is used (never the shared one): the
        one-shot asyncio loop here dies with the thread, and a pooled
        shared client must not be bound to it.
        '''
        try:

            async def _run() -> list[ModelInfo]:
                http = httpx.AsyncClient(timeout=LLM_HTTP_TIMEOUT)
                try:
                    client: AnthropicClient | GeminiClient | OpenAiClient
                    if protocol == AiProtocol.ANTHROPIC.value:
                        client = AnthropicClient(http)
                    elif protocol == AiProtocol.GOOGLE_GEMINI.value:
                        client = GeminiClient(http)
                    else:
                        client = OpenAiClient(http)
                    return await client.fetch_models(base_url, api_key)
                finally:
                    await http.aclose()

            models = asyncio.run(_run())
            payload: tuple[str, str, Any] = (
                "ok",
                provider_id,
                [vars(model) for model in models],
            )
        except LLMError as exc:
            code = f" (HTTP {exc.http_code})" if exc.http_code else ""
            payload = ("error", provider_id, f"{exc}{code}")
        except Exception as exc:  # noqa: BLE001 - surfaced in the UI
            payload = ("error", provider_id, f"Request failed: {exc}")
        self.fetch_finished.emit(payload)

    def _on_fetch_finished(self, payload: object) -> None:
        '''Apply fetch results back into the working provider list.'''
        self._fetch_btn.setEnabled(True)
        self._fetch_btn.setText("Fetch models")
        if not (isinstance(payload, tuple) and len(payload) == 3):
            return
        status, provider_id, data = payload
        provider = next((p for p in self._providers if p["id"] == provider_id), None)
        if provider is None:
            return  # provider removed while fetching
        if status == "error":
            QMessageBox.warning(self, "Fetch models", str(data))
            return
        assert isinstance(data, list)
        provider["models"] = self._merge_models(provider["models"], data)
        if self._current_index() >= 0:
            self._load_provider_fields(self._current_index())

    @staticmethod
    def _merge_models(
        existing: list[dict[str, Any]], fetched: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        '''Merge a fresh catalogue over the stored one.

        Per-model manual reasoning overrides survive a refresh; token
        limits reported by the provider win, previously stored limits are
        kept when the provider does not report them.
        '''
        old_by_id = {
            model["model_id"]: model for model in existing if model.get("model_id")
        }
        merged: list[dict[str, Any]] = []
        for entry in fetched:
            model = AiModelInfo(**entry).model_dump()
            previous = old_by_id.get(model["model_id"])
            if previous is not None:
                model["reasoning_support"] = previous.get("reasoning_support")
                for key in ("context_tokens", "max_output_tokens"):
                    if model[key] is None:
                        model[key] = previous.get(key)
            merged.append(model)
        return merged

    # ------------------------------------------------------------- search

    def apply_filter(self, query: str) -> bool:
        '''Show only rows matching the query; hide empty groups.

        Args:
            query: Search text ("" restores everything; case-insensitive).

        Returns:
            True when at least one row matches.
        '''
        query = (query or "").strip().lower()
        if not query:
            for _text, group, widgets in self._rows:
                for widget in widgets:
                    widget.setVisible(True)
                group.setVisible(True)
            return True
        any_match = False
        group_visible: dict[int, bool] = {}
        for text, group, widgets in self._rows:
            visible = query in text
            group_visible[id(group)] = group_visible.get(id(group), False) or visible
            for widget in widgets:
                widget.setVisible(visible)
            any_match = any_match or visible
        for text, group, _widgets in self._rows:
            group.setVisible(group_visible.get(id(group), False))
        return any_match
