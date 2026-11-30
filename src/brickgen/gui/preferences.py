'''
File:   preferences.py
Brief:  Modal preferences dialog: General and AI pages with search.
Author: Mistress-Lukutar
Date:   2026-11-25
Version: v1.0.0
'''

from __future__ import annotations

import sys

from pydantic import ValidationError
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLineEdit,
    QListWidget,
    QMessageBox,
    QPushButton,
    QSpinBox,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from brickgen.core.exceptions import BrickGenError
from brickgen.gui.ai.preferences_ai import AiSettingsPage
from brickgen.services.app_settings import AppSettings
from brickgen.services.export_service import SUPPORTED_FORMATS
from brickgen.services.fileassoc import (
    ASSOC_EXTENSION,
    associate,
    disassociate,
    is_associated,
)

# Searchable text of the General rows (label + common synonyms), paired
# with the field widget the row shows.
_GENERAL_ROW_TEXTS = {
    "preview_tol": "preview precision mesh tolerance mm",
    "export_tol": "export mesh tolerance mm",
    "preview_ang": "preview angular tolerance rad",
    "export_ang": "export angular tolerance rad",
    "format": "default export format step stl",
    "undo": "undo depth steps history",
    "assoc": "file association bgp associate windows explorer",
}


class PreferencesDialog(QDialog):
    '''Modal editor for application preferences (AppSettings).

    Two pages (General, AI) switched via the left sidebar list; the search
    field above it filters the visible rows across pages.
    '''

    def __init__(self, settings: AppSettings, parent=None) -> None:
        '''Build the two pages from current preferences.

        Args:
            settings: Current application settings.
            parent: Optional parent widget.
        '''
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumSize(840, 560)
        self._settings = settings
        # (key, label widget, field widget) registry for the search filter,
        # filled by _build_general_page.
        self._general_rows: list[tuple[str, QWidget | None, QWidget]] = []

        root = QVBoxLayout(self)

        content = QHBoxLayout()
        root.addLayout(content, 1)

        # --- Left sidebar: search + page list --------------------------
        left = QWidget()
        left_layout = QVBoxLayout(left)
        left_layout.setContentsMargins(0, 0, 0, 0)
        self._search = QLineEdit()
        self._search.setPlaceholderText("Search settings")
        self._search.setClearButtonEnabled(True)
        self._search.textChanged.connect(self._on_search)
        left_layout.addWidget(self._search)
        self._nav = QListWidget()
        self._nav.addItem("General")
        self._nav.addItem("AI")
        left_layout.addWidget(self._nav, 1)
        left.setMinimumWidth(170)
        content.addWidget(left)

        # --- Right: stacked pages --------------------------------------
        self._stack = QStackedWidget()
        self._stack.addWidget(self._build_general_page())
        self._ai_page = AiSettingsPage(settings.ai)
        self._stack.addWidget(self._ai_page)
        content.addWidget(self._stack, 1)

        self._nav.currentRowChanged.connect(self._stack.setCurrentIndex)
        self._nav.setCurrentRow(0)

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        root.addWidget(buttons)

    # ------------------------------------------------------------ building

    def _build_general_page(self) -> QWidget:
        '''Build the classic General page (precisions, format, undo).'''
        page = QWidget()
        layout = QVBoxLayout(page)
        form = QFormLayout()

        self._preview_tol = QDoubleSpinBox()
        self._preview_tol.setRange(0.01, 1.0)
        self._preview_tol.setSingleStep(0.01)
        self._preview_tol.setDecimals(3)
        self._preview_tol.setValue(self._settings.preview_tolerance)
        self._add_general_row(
            form, "Preview precision (mesh), mm", "preview_tol", self._preview_tol
        )

        self._export_tol = QDoubleSpinBox()
        self._export_tol.setRange(0.01, 1.0)
        self._export_tol.setSingleStep(0.01)
        self._export_tol.setDecimals(3)
        self._export_tol.setValue(self._settings.export_tolerance)
        self._add_general_row(
            form, "Export mesh tolerance, mm", "export_tol", self._export_tol
        )

        self._preview_ang = QDoubleSpinBox()
        self._preview_ang.setRange(0.01, 1.0)
        self._preview_ang.setSingleStep(0.01)
        self._preview_ang.setDecimals(3)
        self._preview_ang.setValue(self._settings.preview_angular_tolerance)
        self._add_general_row(
            form,
            "Preview angular tolerance, rad",
            "preview_ang",
            self._preview_ang,
        )

        self._export_ang = QDoubleSpinBox()
        self._export_ang.setRange(0.01, 1.0)
        self._export_ang.setSingleStep(0.01)
        self._export_ang.setDecimals(3)
        self._export_ang.setValue(self._settings.export_angular_tolerance)
        self._add_general_row(
            form, "Export angular tolerance, rad", "export_ang", self._export_ang
        )

        self._format = QComboBox()
        self._format.addItems(list(SUPPORTED_FORMATS))
        self._format.setCurrentText(self._settings.default_format)
        self._add_general_row(form, "Default export format", "format", self._format)

        self._undo_depth = QSpinBox()
        self._undo_depth.setRange(1, 500)
        self._undo_depth.setSingleStep(10)
        self._undo_depth.setValue(self._settings.undo_depth)
        self._undo_depth.setToolTip(
            "How many edit steps the shared Ctrl+Z / Ctrl+Y history keeps."
        )
        self._add_general_row(form, "Undo depth (steps)", "undo", self._undo_depth)

        layout.addLayout(form)

        # --- File-association control ---
        self._assoc_btn = QPushButton()
        self._assoc_btn.setCheckable(False)
        self._assoc_btn.clicked.connect(self._on_associate_clicked)
        self._update_assoc_button_text()
        if sys.platform != "win32":
            self._assoc_btn.setEnabled(False)
            self._assoc_btn.setToolTip("File association is only available on Windows.")
        else:
            self._assoc_btn.setToolTip(
                "Register .bgp files to open with BrickGen.\n"
                "Windows may still ask you to confirm the default app in Settings."
            )
        # Use inline-QSS to match the existing styling of the dialog.
        self._assoc_btn.setStyleSheet(
            "QPushButton {"
            "    padding: 6px 12px;"
            "    border: 1px solid #aaa;"
            "    border-radius: 4px;"
            "    background-color: #f5f5f5;"
            "}"
            "QPushButton:hover { background-color: #e8e8e8; }"
            "QPushButton:disabled { color: #999; background-color: #fafafa; }"
        )
        hbox = QHBoxLayout()
        hbox.addStretch(1)
        hbox.addWidget(self._assoc_btn)
        layout.addLayout(hbox)
        self._general_rows.append((_GENERAL_ROW_TEXTS["assoc"], None, self._assoc_btn))
        layout.addStretch(1)
        return page

    def _add_general_row(
        self, form: QFormLayout, label_text: str, key: str, widget: QWidget
    ) -> None:
        '''Add a form row and register it for the search filter.'''
        form.addRow(label_text, widget)
        self._general_rows.append(
            (_GENERAL_ROW_TEXTS[key], form.labelForField(widget), widget)
        )

    # ------------------------------------------------------------- search

    def _on_search(self, text: str) -> None:
        '''Filter rows on both pages; jump to a matching page.'''
        query = text.strip().lower()
        if not query:
            for _key, label, widget in self._general_rows:
                if label is not None:
                    label.setVisible(True)
                widget.setVisible(True)
            self._ai_page.apply_filter("")
            return
        general_match = False
        for key, label, widget in self._general_rows:
            visible = query in _GENERAL_ROW_TEXTS.get(key, key)
            if label is not None:
                label.setVisible(visible)
            widget.setVisible(visible)
            general_match = general_match or visible
        ai_match = self._ai_page.apply_filter(query)
        if general_match and not ai_match:
            self._nav.setCurrentRow(0)
        elif ai_match and not general_match:
            self._nav.setCurrentRow(1)

    # -------------------------------------------------------------- values

    def get_settings(self) -> AppSettings | None:
        '''Collect both pages into AppSettings.

        Returns:
            Validated settings, or None (with a warning box) when invalid.
            ``recent_projects`` and ``ai.chat_enabled`` pass through from
            the current settings — they are owned elsewhere.
        '''
        values = {
            "preview_tolerance": self._preview_tol.value(),
            "preview_angular_tolerance": self._preview_ang.value(),
            "export_tolerance": self._export_tol.value(),
            "export_angular_tolerance": self._export_ang.value(),
            "default_format": self._format.currentText(),
            "undo_depth": self._undo_depth.value(),
            "recent_projects": self._settings.recent_projects,
            "ai": self._ai_page.get_values(),
        }
        try:
            return AppSettings.model_validate(values)
        except ValidationError as exc:
            QMessageBox.warning(self, "Invalid settings", str(exc))
            return None

    def showEvent(self, event) -> None:  # noqa: N802 - Qt naming
        '''Refresh the association button text each time the dialog opens.'''
        super().showEvent(event)  # type: ignore[attr-defined]
        self._update_assoc_button_text()

    def _update_assoc_button_text(self) -> None:
        '''Set the button label to reflect the current association state.'''
        if is_associated():
            self._assoc_btn.setText(
                f"Associated: {ASSOC_EXTENSION} opens with BrickGen \u2713"
            )
        else:
            self._assoc_btn.setText(f"Associate {ASSOC_EXTENSION} with BrickGen")

    def _on_associate_clicked(self) -> None:
        '''Toggle the .bgp file association after user confirmation.'''
        current = is_associated()
        msg = (
            f'{"Associate" if not current else "Disassociate"} '
            f"{ASSOC_EXTENSION} files with BrickGen?"
        )
        ret = QMessageBox.question(
            self,
            "File Association",
            msg,
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        if ret != QMessageBox.StandardButton.Yes:
            return

        try:
            if current:
                disassociate()
            else:
                associate()
        except BrickGenError as exc:
            QMessageBox.critical(self, "File association", str(exc))
            self._update_assoc_button_text()
            return

        # Success message (non-associated → associated).
        if not current:
            QMessageBox.information(
                self,
                "File Association",
                f"{ASSOC_EXTENSION} files are now associated with BrickGen. "
                "You may need to confirm BrickGen as the default app in "
                "Windows Settings.",
            )
        else:
            QMessageBox.information(
                self,
                "File Association",
                f"{ASSOC_EXTENSION} files have been disassociated from BrickGen.",
            )
        self._update_assoc_button_text()
