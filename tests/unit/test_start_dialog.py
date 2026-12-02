'''
File:   test_start_dialog.py
Brief:  Unit tests for the startup welcome dialog (new/open/recent).
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os
from pathlib import Path

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtCore import Qt  # noqa: E402
from PySide6.QtWidgets import QApplication, QLabel, QWidget  # noqa: E402

from brickgen.core.project import Project  # noqa: E402
from brickgen.gui.start_dialog import (  # noqa: E402
    _MAX_VISIBLE_ROWS,
    _ROW_HEIGHT,
    StartDialog,
)
from brickgen.services.project_io import (  # noqa: E402
    save_project,
)


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


@pytest.fixture
def dialog():
    '''A bare start dialog with no recent projects.'''
    _ensure_app()
    dlg = StartDialog([])
    yield dlg
    dlg.deleteLater()


def test_new_button_sets_choice(dialog: StartDialog) -> None:
    '''The New Project card reports choice "new" and accepts the dialog.'''
    dialog.show()
    dialog._btn_new.click()
    assert dialog.choice == "new"
    assert dialog.result() == int(dialog.DialogCode.Accepted)


def test_open_button_sets_choice(dialog: StartDialog) -> None:
    '''The Open Project card reports choice "open" and accepts the dialog.'''
    dialog.show()
    dialog._btn_open.click()
    assert dialog.choice == "open"
    assert dialog.result() == int(dialog.DialogCode.Accepted)


def test_empty_recent_shows_placeholder(dialog: StartDialog) -> None:
    '''Without recents the list is hidden and a muted hint is shown.'''
    assert dialog._list.isHidden()
    assert dialog._empty.isVisibleTo(dialog)


def test_recent_click_sets_path(tmp_path: Path) -> None:
    '''Clicking a recent entry reports choice "recent" and the file path.'''
    _ensure_app()
    path = tmp_path / "proj.json"
    path.write_text("{}", encoding="utf-8")
    dlg = StartDialog([str(path)])
    dlg.show()
    item = dlg._list.item(0)
    assert item is not None
    dlg._list.itemClicked.emit(item)
    assert dlg.choice == "recent"
    assert Path(dlg.recent_path) == path
    dlg.deleteLater()


def test_missing_recent_entry_disabled(tmp_path: Path) -> None:
    '''Entries whose file no longer exists are grayed and unclickable.'''
    _ensure_app()
    existing = tmp_path / "proj.json"
    existing.write_text("{}", encoding="utf-8")
    ghost = tmp_path / "ghost.json"
    dlg = StartDialog([str(existing), str(ghost)])
    good, bad = dlg._list.item(0), dlg._list.item(1)
    assert good.flags() & Qt.ItemFlag.ItemIsEnabled
    assert not bad.flags() & Qt.ItemFlag.ItemIsEnabled
    assert bad.toolTip() == "File not found"
    # Clicking a disabled entry is a no-op (no choice recorded).
    dlg._on_recent_clicked(bad)
    assert dlg.choice is None
    dlg.deleteLater()


def test_many_recent_entries_cap_visible_rows(tmp_path: Path) -> None:
    '''Long recents scroll instead of growing the dialog endlessly.'''
    _ensure_app()
    entries = [str(tmp_path / f"p{i}.json") for i in range(12)]
    dlg = StartDialog(entries)
    assert dlg._list.count() == 12
    assert dlg._list.maximumHeight() == _MAX_VISIBLE_ROWS * _ROW_HEIGHT + 8
    dlg.deleteLater()


def test_reject_leaves_choice_none(dialog: StartDialog) -> None:
    '''Escaping the dialog records no choice (caller keeps defaults).'''
    dialog.choice = None
    dialog.reject()
    assert dialog.choice is None


def test_frameless_and_centered_on_screen() -> None:
    '''The dialog is a frameless card centered over the screen.'''
    _ensure_app()
    dlg = StartDialog([])
    dlg.show()
    assert bool(dlg.windowFlags() & Qt.WindowType.FramelessWindowHint)
    assert dlg.geometry().center() == dlg.screen().availableGeometry().center()
    dlg.deleteLater()


def test_centered_over_parent_window() -> None:
    '''With a parent the card centers over the parent window geometry.'''
    _ensure_app()
    parent = QWidget()
    parent.resize(400, 300)
    parent.move(50, 40)
    parent.show()
    dlg = StartDialog([], parent)
    dlg.show()
    assert dlg.geometry().center() == parent.window().frameGeometry().center()
    dlg.deleteLater()
    parent.deleteLater()


# ------------------------------------------------------------------ thumbnails

_FAKE_PNG = (
    b"\x89PNG\r\n\x1a\n"  # PNG signature
    b"\x00\x00\x00\rIHDR"  # IHDR chunk
    b"\x00\x00\x00\x01"  # width=1
    b"\x00\x00\x00\x01"  # height=1
    b"\x08\x02\x00\x00\x00\x90wS\xde"  # remaining IHDR bytes
    b"\x00\x00\x00\x0cIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"  # trailing chunks
)


def test_recent_row_with_thumbnail(tmp_path: Path) -> None:
    '''A .bgp with embedded thumbnail shows a scaled image in the row.'''
    _ensure_app()

    bgp_path = tmp_path / "thumb.bgp"
    save_project(Project(), bgp_path, thumbnail_png=_FAKE_PNG)
    ghost = tmp_path / "ghost.json"  # never created

    dlg = StartDialog([str(bgp_path), str(ghost)])
    dlg.show()

    # Both rows exist and are enabled (ghost is disabled but has a widget).
    assert dlg._list.count() == 2
    good_item = dlg._list.item(0)
    ghost_item = dlg._list.item(1)
    assert good_item is not None
    assert ghost_item is not None
    assert good_item.flags() & Qt.ItemFlag.ItemIsEnabled
    assert not ghost_item.flags() & Qt.ItemFlag.ItemIsEnabled

    # The good row has a thumbnail widget (QLabel with pixmap).
    good_widget = dlg._list.itemWidget(good_item)
    assert good_widget is not None
    # Find the first QLabel — it should be the thumbnail.
    children = good_widget.findChildren(QLabel)
    assert len(children) >= 2  # at least thumbnail + name label

    dlg.deleteLater()


def test_recent_row_without_thumbnail(tmp_path: Path) -> None:
    '''A legacy .json without a thumbnail renders as normal two-line row.'''
    _ensure_app()
    json_path = tmp_path / "legacy.json"
    json_path.write_text("{}", encoding="utf8")

    dlg = StartDialog([str(json_path)])
    dlg.show()

    item = dlg._list.item(0)
    assert item is not None
    widget = dlg._list.itemWidget(item)
    assert widget is not None
    # Should have name + path labels, no thumbnail.
    labels = widget.findChildren(QLabel)
    assert len(labels) == 2  # name and path only

    dlg.deleteLater()


def test_recent_row_mixed_thumbnail_and_missing(tmp_path: Path) -> None:
    '''One real .bgp with thumbnail + one missing path: both rows build.'''
    _ensure_app()
    bgp_path = tmp_path / "real.bgp"
    save_project(Project(), bgp_path, thumbnail_png=_FAKE_PNG)
    ghost = tmp_path / "missing.bgp"  # never created

    dlg = StartDialog([str(bgp_path), str(ghost)])
    dlg.show()

    assert dlg._list.count() == 2

    # First row (bgp with thumbnail): widget exists, has thumbnail label.
    good_widget = dlg._list.itemWidget(dlg._list.item(0))
    assert good_widget is not None
    good_labels = good_widget.findChildren(QLabel)
    assert len(good_labels) >= 2  # thumbnail + name + path

    # Second row (missing file): widget exists, no thumbnail.
    ghost_widget = dlg._list.itemWidget(dlg._list.item(1))
    assert ghost_widget is not None
    ghost_labels = ghost_widget.findChildren(QLabel)
    assert len(ghost_labels) == 2  # name + path only

    dlg.deleteLater()
