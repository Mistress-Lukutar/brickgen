'''
File:   test_preferences.py
Brief:  Offscreen GUI tests for the tabbed preferences dialog.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

from PySide6.QtWidgets import QApplication  # noqa: E402

from brickgen.gui.preferences import PreferencesDialog  # noqa: E402
from brickgen.services.app_settings import AppSettings  # noqa: E402


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


def test_pages_and_navigation() -> None:
    '''The dialog has General and AI pages switched via the sidebar.'''
    _ensure_app()
    dialog = PreferencesDialog(AppSettings())
    assert dialog._stack.count() == 2
    assert dialog._nav.count() == 2
    assert dialog._stack.currentIndex() == 0

    dialog._nav.setCurrentRow(1)
    assert dialog._stack.currentIndex() == 1
    # The AI page exists and starts without providers.
    assert dialog._ai_page._providers == []
    dialog.close()


def test_general_values_roundtrip() -> None:
    '''get_settings collects the general fields and preserves recents.'''
    _ensure_app()
    from pathlib import Path

    project = str(Path('C:/some/project.bgp').resolve())
    settings = AppSettings(
        preview_tolerance=0.05,
        default_format='STL',
        undo_depth=123,
        recent_projects=[project],
    )
    dialog = PreferencesDialog(settings)
    dialog._undo_depth.setValue(77)
    updated = dialog.get_settings()
    assert updated is not None
    assert updated.preview_tolerance == 0.05
    assert updated.default_format == 'STL'
    assert updated.undo_depth == 77
    # Recents are owned by the main window and must survive the dialog.
    assert updated.recent_projects == [project]
    dialog.close()


def test_ai_page_editing_and_collection() -> None:
    '''Providers added on the AI page land in the collected settings.'''
    _ensure_app()
    dialog = PreferencesDialog(AppSettings())
    dialog._nav.setCurrentRow(1)

    page = dialog._ai_page
    page._on_add_provider()
    assert len(page._providers) == 1
    provider = page._providers[0]
    assert provider['base_url'] == 'https://api.openai.com/v1'

    page._label.setText('My provider')
    page._on_label_edited()
    page._key.setText('sk-abc')
    page._on_key_edited()
    assert provider['label'] == 'My provider'
    assert provider['api_key'] == 'sk-abc'

    updated = dialog.get_settings()
    assert updated is not None
    assert updated.ai.chat_enabled is False  # passthrough, not editable here
    assert [p.label for p in updated.ai.providers] == ['My provider']
    assert updated.ai.active_provider_id == provider['id']
    dialog.close()


def test_ai_page_search_filter() -> None:
    '''The AI page filter hides non-matching rows and reports matches.'''
    _ensure_app()
    dialog = PreferencesDialog(AppSettings())
    dialog._nav.setCurrentRow(1)
    dialog.show()
    page = dialog._ai_page

    assert page.apply_filter('temperature') is True
    assert page._temperature.isVisible()
    assert not page._key.isVisible()

    assert page.apply_filter('nonexistent-setting') is False
    assert page.apply_filter('') is True
    assert page._key.isVisible()
    dialog.close()


def test_general_search_filters_rows() -> None:
    '''Typing in the search field hides non-matching General rows.'''
    _ensure_app()
    dialog = PreferencesDialog(AppSettings())
    dialog.show()
    dialog._on_search('undo')
    assert dialog._undo_depth.isVisible()
    assert not dialog._preview_tol.isVisible()
    dialog._on_search('')
    assert dialog._preview_tol.isVisible()
    dialog.close()
