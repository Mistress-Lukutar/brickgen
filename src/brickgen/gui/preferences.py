'''
File:   preferences.py
Brief:  Modal preferences dialog: precisions and default export format.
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
    QMessageBox,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
)

from brickgen.core.exceptions import BrickGenError
from brickgen.services.app_settings import AppSettings
from brickgen.services.export_service import SUPPORTED_FORMATS
from brickgen.services.fileassoc import (
    ASSOC_EXTENSION,
    associate,
    disassociate,
    is_associated,
)


class PreferencesDialog(QDialog):
    '''Modal editor for application preferences (AppSettings).'''

    def __init__(self, settings: AppSettings, parent=None) -> None:
        '''Build the form from current preferences.

        Args:
            settings: Current application settings.
            parent: Optional parent widget.
        '''
        super().__init__(parent)
        self.setWindowTitle("Preferences")
        self.setMinimumWidth(380)

        layout = QVBoxLayout(self)
        form = QFormLayout()

        self._preview_tol = QDoubleSpinBox()
        self._preview_tol.setRange(0.01, 1.0)
        self._preview_tol.setSingleStep(0.01)
        self._preview_tol.setDecimals(3)
        self._preview_tol.setValue(settings.preview_tolerance)
        form.addRow("Preview precision (mesh), mm", self._preview_tol)

        self._export_tol = QDoubleSpinBox()
        self._export_tol.setRange(0.01, 1.0)
        self._export_tol.setSingleStep(0.01)
        self._export_tol.setDecimals(3)
        self._export_tol.setValue(settings.export_tolerance)
        form.addRow("Export mesh tolerance, mm", self._export_tol)

        self._preview_ang = QDoubleSpinBox()
        self._preview_ang.setRange(0.01, 1.0)
        self._preview_ang.setSingleStep(0.01)
        self._preview_ang.setDecimals(3)
        self._preview_ang.setValue(settings.preview_angular_tolerance)
        form.addRow("Preview angular tolerance, rad", self._preview_ang)

        self._export_ang = QDoubleSpinBox()
        self._export_ang.setRange(0.01, 1.0)
        self._export_ang.setSingleStep(0.01)
        self._export_ang.setDecimals(3)
        self._export_ang.setValue(settings.export_angular_tolerance)
        form.addRow("Export angular tolerance, rad", self._export_ang)

        self._format = QComboBox()
        self._format.addItems(list(SUPPORTED_FORMATS))
        self._format.setCurrentText(settings.default_format)
        form.addRow("Default export format", self._format)

        self._undo_depth = QSpinBox()
        self._undo_depth.setRange(1, 500)
        self._undo_depth.setSingleStep(10)
        self._undo_depth.setValue(settings.undo_depth)
        self._undo_depth.setToolTip(
            "How many edit steps the shared Ctrl+Z / Ctrl+Y history keeps."
        )
        form.addRow("Undo depth (steps)", self._undo_depth)

        layout.addLayout(form)

        # --- File-association control ---
        self._assoc_btn = QPushButton()
        self._assoc_btn.setCheckable(False)
        self._assoc_btn.clicked.connect(self._on_associate_clicked)
        self._update_assoc_button_text()
        if sys.platform != "win32":
            self._assoc_btn.setEnabled(False)
            self._assoc_btn.setToolTip(
                "File association is only available on Windows."
            )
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

        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def get_settings(self) -> AppSettings | None:
        '''Collect the form into AppSettings.

        Returns:
            Validated settings, or None (with a warning box) when invalid.
        '''
        values = {
            "preview_tolerance": self._preview_tol.value(),
            "preview_angular_tolerance": self._preview_ang.value(),
            "export_tolerance": self._export_tol.value(),
            "export_angular_tolerance": self._export_ang.value(),
            "default_format": self._format.currentText(),
            "undo_depth": self._undo_depth.value(),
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
            self._assoc_btn.setText(
                f"Associate {ASSOC_EXTENSION} with BrickGen"
            )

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
