'''
File:   test_app_tabs.py
Brief:  Integration tests for the MainWindow tab integration (S4).
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication, QFileDialog  # noqa: E402

from brickgen.core.project import (  # noqa: E402
    PRINT_STAGING_BED,
    BlockInstance,
    ExportSettings,
    PrintBedSettings,
    ViewSettings,
)
from brickgen.gui.app import MainWindow  # noqa: E402
from brickgen.services import app_settings as asm  # noqa: E402
from brickgen.services.app_settings import AppSettings  # noqa: E402
from brickgen.services.placement_service import (  # noqa: E402
    BED_GAP_MM,
    block_footprints,
    local_position,
    piece_dims,
    sync_pieces,
    world_position,
)
from brickgen.services.project_io import read_thumbnail, save_project  # noqa: E402

# vtk 9.6 numpy_support sets .shape on arrays, deprecated in numpy 2.5; the
# warning fires from the preview pipeline exercised by the app smoke test.
pytestmark = pytest.mark.filterwarnings(
    "ignore:Setting the shape on a NumPy Array:DeprecationWarning"
)


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


def _wait_applied(window: MainWindow, timeout_s: float = 120.0) -> None:
    '''Pump Qt events until the first generation lands.'''
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if window._applied_context is not None:
            return
        time.sleep(0.05)
    pytest.fail(f"Generation did not land within {timeout_s}s")


@pytest.fixture(scope='module')
def window() -> Iterator[MainWindow]:
    '''One MainWindow for the whole module: a full generation run takes
    tens of seconds and spawns worker processes, so per-test windows would
    exhaust memory (the OpenBLAS allocation failures seen earlier).'''
    _ensure_app()
    win = MainWindow()
    win.resize(1200, 760)
    win.show()  # offscreen; makes isVisible()/isHidden() assertions meaningful
    _wait_applied(win)
    yield win
    # Clear the dirty flag first: closeEvent opens a modal "unsaved changes"
    # prompt otherwise, which would block forever under the offscreen platform.
    win._dirty = False
    win._jobs.close()  # first so the executor is shut down even without closeEvent
    win.close()


def _reset_state(win: MainWindow) -> None:
    '''Restore the pristine one-block project state before a test.

    Blocks are trimmed to the first default block (quantity 1), bed
    settings return to defaults and the piece list is rebuilt from
    scratch (which also resets flips and selection).
    '''
    win._project.blocks[:] = [win._project.blocks[0]]
    win._project.blocks[0].quantity = 1
    win._project.blocks[0].quantity_linked = False
    win._project.print_layout.beds = PrintBedSettings()
    win._project.print_layout.pieces.clear()
    win._project.assemble.pieces.clear()
    win._aselection = set()
    win._aprimary = None
    win._block_meshes_flipped = [None] * len(win._block_meshes)
    win._pselection = set()
    win._pprimary = None
    win._placement_panel.set_beds(win._project.print_layout.beds)
    win._placement_view.set_print_beds(win._project.print_layout.beds)
    win._sync_placement()


# ===========================================================================


def test_tabs_switch_sidebar_and_library(window: MainWindow) -> None:
    '''3 tabs with correct titles; switch to 1 -> assemble panel/parts,
    switch to 2 -> export panel, quantity actions disabled; back to 0
    restores library + planning state.'''
    QApplication.processEvents()

    # Verify tab structure.
    assert window._tabs.count() == 3
    assert window._tabs.tabText(0) == "Planning"
    assert window._tabs.tabText(1) == "Assemble"
    assert window._tabs.tabText(2) == "Print placement"

    # Switch to tab 1 (assemble).
    window._tabs.setCurrentIndex(1)
    QApplication.processEvents()
    assert window._sidebar_stack.currentIndex() == 1
    assert window._sidebar_stack.currentWidget() is window._assemble_panel
    assert window._right_stack.currentIndex() == 1
    assert window._right_stack.currentWidget() is window._parts_panel
    assert not window._act_qty_labels.isEnabled()

    # Switch to tab 2 (placement).
    window._tabs.setCurrentIndex(2)
    QApplication.processEvents()
    assert window._sidebar_stack.currentIndex() == 2
    assert window._right_stack.currentIndex() == 2
    assert window._right_stack.currentWidget() is window._export_panel
    assert not window._act_qty_labels.isEnabled()

    # Switch back to tab 0 (planning).
    window._tabs.setCurrentIndex(0)
    QApplication.processEvents()
    assert window._sidebar_stack.currentIndex() == 0
    assert window._right_stack.currentIndex() == 0
    assert window._right_stack.currentWidget() is window._library
    assert window._act_qty_labels.isEnabled()


def test_default_project_syncs_pieces(window: MainWindow) -> None:
    '''The default one-block project produces exactly one piece on bed 0
    and the placement view has zone overlays.'''
    _reset_state(window)

    pieces = window._project.print_layout.pieces
    assert len(pieces) == 1
    assert pieces[0].bed == 0

    # Placement view should have zone actors (at minimum).
    assert len(window._placement_view._zone_actors) >= 2


def test_flip_selected_piece(window: MainWindow) -> None:
    '''Select piece 0 via _on_placement_selection; flip it True.
    piece.flipped is True, scene still has actors, project dirty flag set.'''
    _reset_state(window)
    pieces = window._project.print_layout.pieces
    assert len(pieces) == 1

    # Select piece 0.
    window._on_placement_selection((frozenset({0}), 0))
    assert window._pselection == {0}
    assert window._pprimary == 0

    # Flip it.
    window._on_piece_flip_changed(True)
    assert pieces[0].flipped is True
    assert window._dirty is True


def test_frame_selection_picks_primary(window: MainWindow) -> None:
    '''A rubber-band payload (selection, None) picks the lowest selected
    index as primary, so the inspector stays active on framed selections.

    The frame selection emits no primary (no piece was clicked); without
    the fallback the "Selected piece" group stayed disabled although move
    operations worked fine.
    '''
    _reset_state(window)
    window._project.blocks[0].quantity = 2
    window._sync_placement()
    assert len(window._project.print_layout.pieces) == 2

    window._on_placement_selection((frozenset({0, 1}), None))
    assert window._pselection == {0, 1}
    assert window._pprimary == 0
    assert window._placement_panel._inspector_group.isEnabled()

    # An empty frame selection keeps the inspector disabled.
    window._on_placement_selection((frozenset(), None))
    assert window._pselection == set()
    assert window._pprimary is None
    assert not window._placement_panel._inspector_group.isEnabled()


def test_bed_count_clamp(window: MainWindow) -> None:
    '''_on_placement_beds_changed with count=2; _on_piece_bed_changed(2) ->
    piece.bed==1; then beds count=1 -> piece.bed==-1.'''
    _reset_state(window)

    beds = PrintBedSettings(width=220, depth=220, count=2, gap=4)
    window._project.print_layout.beds = beds
    window._placement_panel.set_beds(beds)

    pieces = window._project.print_layout.pieces
    assert len(pieces) == 1

    # Move the piece to bed index 1. The app handler receives the already
    # panel-mapped 0-based bed index (spin value 2 maps to index 1).
    window._pselection = {0}
    window._pprimary = 0
    window._on_piece_bed_changed(1)
    assert pieces[0].bed == 1

    # Reduce the bed count back to 1: the piece no longer fits any bed.
    beds_small = PrintBedSettings(width=220, depth=220, count=1, gap=4)
    window._on_placement_beds_changed(beds_small)
    assert pieces[0].bed == PRINT_STAGING_BED


def test_move_piece_between_zones(window: MainWindow) -> None:
    '''Beds count 2; a drop past the zone-assignment boundary lands the piece
    in bed 1, CLAMPED so its footprint stays inside bed 1's margins (a drop
    past the edge must not poke into the neighboring bed).'''
    _reset_state(window)

    beds = PrintBedSettings(width=220.0, depth=220.0, count=2, gap=4.0)
    window._project.print_layout.beds = beds
    window._placement_panel.set_beds(beds)

    pieces = window._project.print_layout.pieces
    assert len(pieces) >= 1

    # Move piece 0 to bed 1 zone (5 mm past the boundary, outside bed 1's
    # left margin: the raw local x would be negative).
    target_wx = beds.width + BED_GAP_MM / 2.0 + 5.0
    moves = {0: (target_wx, 10.0)}
    window._on_placement_pieces_moved(moves)

    assert pieces[0].bed == 1
    fp = block_footprints(window._project)
    w, d = piece_dims(pieces[0], fp)
    assert pieces[0].position_x == pytest.approx(beds.gap + w / 2, abs=0.01)
    # y was already inside the margins: kept as dropped.
    assert pieces[0].position_y == pytest.approx(10.0, abs=0.01)

    # A drop inside the valid area keeps the exact local position.
    target_wx2 = beds.width + BED_GAP_MM + 60.0
    window._on_placement_pieces_moved({0: (target_wx2, 30.0)})
    expected_local = local_position(target_wx2, 30.0, 1, beds)
    assert pieces[0].position_x == pytest.approx(expected_local[0], abs=0.01)
    assert pieces[0].position_y == pytest.approx(expected_local[1], abs=0.01)


def test_move_piece_resolves_overlap(window: MainWindow) -> None:
    '''Dropping a piece onto another shifts it to the nearest free spot.'''
    _reset_state(window)

    beds = PrintBedSettings(width=220.0, depth=220.0, count=1, gap=4.0)
    window._project.print_layout.beds = beds
    window._project.blocks[0].quantity = 2
    window._sync_placement()
    pieces = window._project.print_layout.pieces
    assert len(pieces) == 2

    # Drop piece 1 exactly onto piece 0.
    wx, wy = world_position(pieces[0], beds)
    window._on_placement_pieces_moved({1: (wx, wy)})

    # Piece 1 was shifted to the nearest conflict-free spot, piece 0 kept
    # its position; nothing overlaps.
    fp = block_footprints(window._project)
    w0, d0 = piece_dims(pieces[0], fp)
    w1, d1 = piece_dims(pieces[1], fp)
    separated_x = (
        abs(pieces[0].position_x - pieces[1].position_x)
        >= (w0 + w1) / 2 + beds.gap - 1e-6
    )
    separated_y = (
        abs(pieces[0].position_y - pieces[1].position_y)
        >= (d0 + d1) / 2 + beds.gap - 1e-6
    )
    assert separated_x or separated_y
    assert pieces[1].bed == 0


def test_auto_place_handler(window: MainWindow) -> None:
    '''Two blocks (2x2 qty 2 each); _on_placement_auto_place([0])
    -> 4 pieces all on bed 0, none staged.'''
    _reset_state(window)

    # Make the default block a 2x2 with quantity 2 and add a second block.
    window._project.blocks[0].quantity = 2
    window._project.blocks.append(
        BlockInstance(uid="blk2", cells_x=2, cells_y=2, quantity=2)
    )
    sync_pieces(window._project)

    # Auto-place on bed 0.
    window._on_placement_auto_place([0])

    pieces = window._project.print_layout.pieces
    assert len(pieces) == 4  # 2 + 2
    assert all(p.bed == 0 for p in pieces)
    assert all(p.bed != PRINT_STAGING_BED for p in pieces)


def test_panel_beds_signal_updates_project(window: MainWindow) -> None:
    '''_on_placement_beds_changed(width=200) -> project and view pick it up;
    restoring the original width returns to the default.'''
    _reset_state(window)

    original_width = window._project.print_layout.beds.width

    # Emit beds_changed from panel with width=200.
    new_beds = PrintBedSettings(
        width=200.0,
        depth=window._project.print_layout.beds.depth,
        count=window._project.print_layout.beds.count,
        gap=window._project.print_layout.beds.gap,
    )
    window._on_placement_beds_changed(new_beds)

    assert window._project.print_layout.beds.width == 200.0
    assert window._placement_view.beds().width == 200.0

    # Restore original.
    orig_beds = PrintBedSettings(
        width=original_width,
        depth=window._project.print_layout.beds.depth,
        count=window._project.print_layout.beds.count,
        gap=window._project.print_layout.beds.gap,
    )
    window._on_placement_beds_changed(orig_beds)
    assert window._project.print_layout.beds.width == original_width


def test_piece_gap_change_keeps_positions(window: MainWindow) -> None:
    '''Regression: changing ONLY the piece gap must not touch any piece.

    The gap feeds packing and collision checks only — no repack, no
    staging migration, every piece keeps its bed and position.
    '''
    _reset_state(window)
    window._project.blocks[0].quantity = 3
    window._sync_placement()
    pieces = window._project.print_layout.pieces
    assert len(pieces) == 3
    before = [(p.bed, p.position_x, p.position_y, p.rotated90) for p in pieces]

    beds0 = window._project.print_layout.beds
    new_beds = PrintBedSettings(
        width=beds0.width,
        depth=beds0.depth,
        count=beds0.count,
        gap=beds0.gap + 2.0,
    )
    window._on_placement_beds_changed(new_beds)

    # Settings applied, but no piece moved or staged.
    assert window._project.print_layout.beds.gap == new_beds.gap
    after = [(p.bed, p.position_x, p.position_y, p.rotated90) for p in pieces]
    assert after == before
    assert all(p.bed != PRINT_STAGING_BED for p in pieces)


def test_rotated_piece_builds_variant_mesh(window: MainWindow) -> None:
    '''A rotated90 piece renders from the orientation variant cache.'''
    _reset_state(window)
    pieces = window._project.print_layout.pieces
    assert len(pieces) == 1

    pieces[0].rotated90 = True
    window._after_placement_change()

    # The variant (block 0, not flipped, rotated) was built and cached.
    assert (0, False, True) in window._mesh_variants
    variant = window._mesh_variants[(0, False, True)]
    assert variant.n_points > 0
    # The viewport still shows the piece.
    assert len(window._placement_view._block_actors) == 1


def test_view_settings_stored_in_project(window: MainWindow) -> None:
    '''Grid/View menu toggles mutate ``project.view`` and dirty the project;
    ``_apply_view_settings`` pushes the values into the previews.'''
    _reset_state(window)
    window._project.view = ViewSettings()
    window._apply_view_settings()
    window._dirty = False

    # Planning-tab grid toggle lands in the project view.
    window._tabs.setCurrentIndex(0)
    window._act_show_grid.setChecked(True)
    assert window._project.view.grid_enabled is True
    assert window._preview._grid_enabled is True
    assert window._dirty is True

    # Assemble-tab grid toggle uses its own per-project flag and the base
    # class's origin-centered floor grid.
    window._tabs.setCurrentIndex(1)
    window._act_show_grid.setChecked(True)
    assert window._project.assemble.view.grid_enabled is True
    assert window._assemble_view._grid_enabled is True

    # Placement-tab grid toggle uses its own flag (per-bed grids, never the
    # base class's infinite floor grid).
    window._tabs.setCurrentIndex(2)
    window._act_show_grid.setChecked(True)
    assert window._project.view.placement_grid_enabled is True
    assert window._placement_view._bed_grid_enabled is True
    assert window._placement_view._grid_actors == []

    # Scale / snap / labels are shared project-level values.
    window._tabs.setCurrentIndex(0)
    window._act_grid_scale[2.0].trigger()
    window._act_snap.setChecked(True)
    window._act_qty_labels.setChecked(True)
    window._act_qty_positions["top"].trigger()
    view = window._project.view
    assert view.grid_scale == 2.0
    assert view.grid_snap is True
    assert view.quantity_labels_enabled is True
    assert view.quantity_label_position == "top"
    assert window._preview._grid_scale == 2.0
    assert window._preview._grid_snap is True
    assert window._preview._qty_enabled is True
    assert window._preview._qty_position == "top"

    # Restore pristine state for the following tests.
    window._project.view = ViewSettings()
    window._apply_view_settings()
    window._dirty = False


def test_enforce_no_overlap_repairs_packed_state(window: MainWindow) -> None:
    '''The post-pack invariant repair fixes any overlapping piece pair.'''
    _reset_state(window)

    beds = PrintBedSettings(width=220.0, depth=220.0, count=1, gap=4.0)
    window._project.print_layout.beds = beds
    window._project.blocks[0].quantity = 2
    window._sync_placement()
    pieces = window._project.print_layout.pieces
    assert len(pieces) == 2

    # Simulate an overlap reaching the viewport (e.g. from a stale path):
    # piece 1 sits exactly on piece 0.
    pieces[1].bed = 0
    pieces[1].position_x = pieces[0].position_x
    pieces[1].position_y = pieces[0].position_y

    window._enforce_no_overlap()

    fp = block_footprints(window._project)
    w0, d0 = piece_dims(pieces[0], fp)
    w1, d1 = piece_dims(pieces[1], fp)
    separated_x = (
        abs(pieces[0].position_x - pieces[1].position_x)
        >= (w0 + w1) / 2 + beds.gap - 1e-6
    )
    separated_y = (
        abs(pieces[0].position_y - pieces[1].position_y)
        >= (d0 + d1) / 2 + beds.gap - 1e-6
    )
    assert separated_x or separated_y
    assert pieces[1].bed == 0


def _wait_export_done(win: MainWindow, timeout_s: float = 120.0) -> None:
    '''Pump Qt events until the export job queue drains.'''
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if not win._export_meta:
            return
        time.sleep(0.05)
    pytest.fail(f"Export did not finish within {timeout_s}s")


def test_edit_menu_structure(window: MainWindow) -> None:
    '''The menu bar is File, Edit, View, Grid; Edit carries the shared
    commands with their shortcuts.'''
    menubar = window.menuBar()
    titles = [action.text() for action in menubar.actions()]
    assert titles == ["&File", "&Edit", "&View", "&Grid"]

    assert window._act_undo.shortcut().toString() == "Ctrl+Z"
    assert any(s.toString() == "Ctrl+Y" for s in window._act_redo.shortcuts())
    assert window._act_copy.shortcut().toString() == "Ctrl+C"
    assert window._act_paste.shortcut().toString() == "Ctrl+V"
    assert window._act_select_all.shortcut().toString() == "Ctrl+A"

    # A pristine window has no history: undo/redo disabled.
    window._reset_edit_history()
    assert window._act_undo.isEnabled() is False
    assert window._act_redo.isEnabled() is False
    # Cross-select is a checkable toggle, off by default.
    assert window._act_cross_select.isCheckable() is True
    assert window._act_cross_select.isChecked() is False


def test_undo_redo_add_block(window: MainWindow) -> None:
    '''Add block pushes an undo step; undo/redo restore both sides.'''
    window._tabs.setCurrentIndex(0)
    _reset_state(window)
    window._reset_edit_history()
    window._dirty = False
    count0 = len(window._project.blocks)

    window._on_add_block()
    assert len(window._project.blocks) == count0 + 1
    assert window._act_undo.isEnabled() is True
    assert window._act_redo.isEnabled() is False

    window._on_undo()
    assert len(window._project.blocks) == count0
    assert window._act_redo.isEnabled() is True

    window._on_redo()
    assert len(window._project.blocks) == count0 + 1

    window._reset_edit_history()
    window._dirty = False


def test_copy_paste_blocks(window: MainWindow) -> None:
    '''Planning copy/paste appends independent block copies (new uids).'''
    window._tabs.setCurrentIndex(0)
    _reset_state(window)
    window._reset_edit_history()
    window._dirty = False
    count0 = len(window._project.blocks)

    window._selection = {0}
    window._primary = 0
    window._on_copy()
    window._on_paste()

    assert len(window._project.blocks) == count0 + 1
    source = window._project.blocks[0]
    pasted = window._project.blocks[-1]
    assert pasted.uid != source.uid
    assert pasted.cells_x == source.cells_x
    assert pasted.cells_y == source.cells_y
    assert pasted.color == source.color
    assert window._selection == {count0}
    assert window._primary == count0

    window._reset_edit_history()
    window._dirty = False


def test_copy_paste_pieces_increments_quantity(window: MainWindow) -> None:
    '''Placement paste adds a physical copy: quantity +1, one new piece.'''
    window._tabs.setCurrentIndex(2)
    _reset_state(window)
    window._reset_edit_history()
    window._dirty = False
    pieces0 = len(window._project.print_layout.pieces)
    qty0 = window._project.blocks[0].quantity

    window._pselection = {0}
    window._pprimary = 0
    window._on_copy()
    window._on_paste()

    pieces = window._project.print_layout.pieces
    assert window._project.blocks[0].quantity == qty0 + 1
    assert len(pieces) == pieces0 + 1
    assert pieces[-1].uid != pieces[0].uid
    assert pieces[-1].block_uid == pieces[0].block_uid

    window._reset_edit_history()
    window._dirty = False


def test_select_all_blocks_and_pieces(window: MainWindow) -> None:
    '''Ctrl+A selects every block on planning and every piece on placement.'''
    _reset_state(window)
    window._reset_edit_history()
    window._dirty = False

    # Planning: add one more block, then select all.
    window._tabs.setCurrentIndex(0)
    window._project.blocks.append(BlockInstance(cells_x=3, cells_y=2))
    window._on_select_all()
    assert window._selection == {0, 1}
    assert window._primary == 0

    # Placement: two pieces now (one per block), select all.
    window._tabs.setCurrentIndex(2)
    window._sync_placement()
    window._on_select_all()
    n_pieces = len(window._project.print_layout.pieces)
    assert n_pieces == 2
    assert window._pselection == {0, 1}
    assert window._pprimary == 0

    _reset_state(window)
    window._dirty = False


def test_cross_select_mode(window: MainWindow) -> None:
    '''Cross-select maps planning block selection to ALL its piece copies.'''
    _reset_state(window)
    window._reset_edit_history()
    window._dirty = False
    # Two copies of block 0 -> two pieces.
    window._project.blocks[0].quantity = 2
    window._sync_placement()
    assert len(window._project.print_layout.pieces) == 2

    window._tabs.setCurrentIndex(0)
    window._act_cross_select.setChecked(True)
    window._selection = {0}
    window._primary = 0

    window._tabs.setCurrentIndex(2)
    QApplication.processEvents()
    assert window._pselection == {0, 1}
    assert window._pprimary == 0

    # Disabled toggle: switching tabs no longer forces the selection.
    window._tabs.setCurrentIndex(0)
    window._act_cross_select.setChecked(False)
    window._pselection = set()
    window._pprimary = None
    window._tabs.setCurrentIndex(2)
    assert window._pselection == set()

    _reset_state(window)
    window._dirty = False


def test_export_settings_persist_in_project(window: MainWindow) -> None:
    '''Export panel edits land in the project model (persisted JSON).'''
    window._tabs.setCurrentIndex(2)
    _reset_state(window)
    window._dirty = False

    window._export_panel.set_settings(
        ExportSettings(format="3MF", tolerance=0.25, per_bed_files=False)
    )
    assert window._project.export == ExportSettings()
    # Panel -> project only via the change signal handler (widget edits):
    window._export_panel._combo_format.setCurrentText("BREP")
    assert window._project.export.format == "BREP"
    assert window._dirty is True

    # Programmatic project sync (open/new/undo path).
    window._project.export = ExportSettings(format="AMF", tolerance=0.3)
    window._export_panel.set_settings(window._project.export)
    assert window._export_panel.collect_settings() == window._project.export

    window._project.export = ExportSettings()
    window._dirty = False


def test_export_print_per_bed_files(
    window: MainWindow, tmp_path: Any, monkeypatch: Any
) -> None:
    '''Per-bed export writes <stem>_bedNN.<ext> using project settings.'''
    window._tabs.setCurrentIndex(2)
    _reset_state(window)
    window._dirty = False
    window._project.export = ExportSettings(
        format="STL", tolerance=0.05, per_bed_files=True
    )
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    window._on_export_print()
    _wait_export_done(window)

    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["brickgen-layout_bed01.stl"]

    window._project.export = ExportSettings()
    window._dirty = False


def test_export_print_single_file(
    window: MainWindow, tmp_path: Any, monkeypatch: Any
) -> None:
    '''Single-file export writes <stem>.<ext> with all beds combined.'''
    window._tabs.setCurrentIndex(2)
    _reset_state(window)
    window._dirty = False
    window._project.export = ExportSettings(
        format="STL", tolerance=0.05, per_bed_files=False
    )
    monkeypatch.setattr(
        QFileDialog, "getExistingDirectory", lambda *a, **k: str(tmp_path)
    )
    window._on_export_print()
    _wait_export_done(window)

    names = sorted(p.name for p in tmp_path.iterdir())
    assert names == ["brickgen-layout.stl"]

    window._project.export = ExportSettings()
    window._dirty = False


# ===========================================================================
# Project open, recent projects and the startup dialog wiring


def _isolate_settings(window: MainWindow, monkeypatch: Any, tmp_path: Any) -> None:
    '''Redirect app-settings persistence to tmp; start from a clean list.'''
    monkeypatch.setattr(
        asm, "app_settings_path", lambda: Path(tmp_path) / "settings.json"
    )
    window._app_settings = AppSettings()
    window._rebuild_recent_menu()


def test_load_project_path_loads_and_records_recent(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''_load_project_path loads a saved project and records it as recent.'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    path = tmp_path / "proj.bgp"
    save_project(window._project, path)

    assert window._load_project_path(str(path)) is True
    assert window._project_path == path
    assert window._dirty is False
    assert [Path(p) for p in window._app_settings.recent_projects] == [path]
    names = [a.text() for a in window._recent_menu.actions() if not a.isSeparator()]
    assert names == ["proj.bgp", "Clear Recent List"]

    _wait_applied(window)  # scene regenerated for the tests that follow
    window._dirty = False


def test_write_project_embeds_thumbnail(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''_write_project renders a thumbnail and embeds it in the saved .bgp.

    The render source prefers the ASSEMBLE scene; the planning scene is
    only the fallback while nothing is assembled.
    '''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    path = tmp_path / "proj.bgp"

    # Ensure the scene has been built (generation must have landed).
    _wait_applied(window)
    window._dirty = False

    # Real end-to-end render: assemble scene is empty here, so the hook
    # must fall back to the planning scene and still embed a valid PNG.
    assert window._write_project(path) is True
    thumb = read_thumbnail(path)
    assert thumb is not None
    assert thumb[:4] == b'\x89PNG'

    # Recorder: capture which scene snapshot the hook renders.
    recorded: list[tuple[list, list, list]] = []
    fake_png = b'\x89PNG\r\n\x1a\n' + b'renderer-output'
    monkeypatch.setattr(
        'brickgen.gui.app.render_scene_png',
        lambda meshes, colors, meta: (
            recorded.append((meshes, colors, meta)) or fake_png
        ),
    )

    # Assemble scene still empty -> hook falls back to the planning scene.
    path2 = tmp_path / 'fallback.bgp'
    assert window._write_project(path2) is True
    meshes, colors, meta = recorded[-1]
    assert meshes == window._preview.scene_snapshot()[0]
    assert meta == window._preview.scene_snapshot()[2]

    # Non-empty assemble scene wins over the planning scene. The meshes only
    # need the n_points contract the hook checks before choosing the source.
    fake_meshes = [SimpleNamespace(n_points=3)]
    fake_colors = ['#123456']
    fake_meta = [{'pos_x': 1.0, 'pos_y': 2.0, 'pos_z': 3.0, 'rot_z': 1}]
    monkeypatch.setattr(
        window._assemble_view,
        'scene_snapshot',
        lambda: (fake_meshes, fake_colors, fake_meta),
    )
    path3 = tmp_path / 'assemble.bgp'
    assert window._write_project(path3) is True
    assert recorded[-1][0] is fake_meshes
    assert recorded[-1][1] is fake_colors
    assert recorded[-1][2] is fake_meta
    assert read_thumbnail(path3) == fake_png
    window._dirty = False


def test_load_project_path_invalid_file(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''A corrupt file reports the failure and keeps the current project.'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    before = window._project

    # Plain-garbage JSON (not starting with PK magic): loader detects legacy.
    bad_json = tmp_path / "broken.json"
    bad_json.write_text("{nope", encoding="utf-8")
    boxes: list[str] = []
    monkeypatch.setattr(
        "brickgen.gui.app.QMessageBox.critical",
        lambda *a, **k: boxes.append(str(a[2])),
    )

    assert window._load_project_path(str(bad_json)) is False
    assert len(boxes) == 1
    assert "legacy" in boxes[0]
    assert window._project is before

    # Corrupt ZIP container (starts with PK magic but invalid contents).
    boxes.clear()
    bad_zip = tmp_path / "broken.bgp"
    bad_zip.write_bytes(b"PK\x03\x04" + b"\x00" * 100)

    assert window._load_project_path(str(bad_zip)) is False
    assert len(boxes) == 1
    assert "not a valid ZIP file" in boxes[0]
    assert window._project is before
    window._dirty = False


def test_recent_menu_dedupe_missing_clear(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''Recent list dedupes, disables missing files and clears on request.'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    path = tmp_path / "one.bgp"
    save_project(window._project, path)

    window._add_recent_project(path)
    window._add_recent_project(path)  # duplicate -> still one entry
    assert [Path(p) for p in window._app_settings.recent_projects] == [path]
    actions = {
        a.text(): a for a in window._recent_menu.actions() if not a.isSeparator()
    }
    assert set(actions) == {"one.bgp", "Clear Recent List"}
    assert actions["one.bgp"].isEnabled()

    ghost = tmp_path / "ghost.bgp"  # never created
    window._add_recent_project(ghost)
    actions = {
        a.text(): a for a in window._recent_menu.actions() if not a.isSeparator()
    }
    assert not actions["ghost.bgp"].isEnabled()

    window._on_clear_recent()
    assert window._app_settings.recent_projects == []
    actions = {
        a.text(): a for a in window._recent_menu.actions() if not a.isSeparator()
    }
    assert set(actions) == {"Clear Recent List"}
    assert not actions["Clear Recent List"].isEnabled()
    window._dirty = False


def test_maybe_show_start_dialog_new(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''A "new" choice keeps the untitled default project loaded.'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    window._dirty = False  # _reset_state marks the scene dirty via sync
    window._project_path = None  # simulate the fresh-startup state
    calls: list[str] = []

    class _StubDialog:
        def __init__(self, recent: list[str], parent: Any = None) -> None:
            self.choice = "new"
            self.recent_path = None

        def exec(self) -> int:
            calls.append("exec")
            return 1

    monkeypatch.setattr("brickgen.gui.app.StartDialog", _StubDialog)
    window.maybe_show_start_dialog()
    assert calls == ["exec"]
    assert window._project_path is None
    assert window._dirty is False


def test_maybe_show_start_dialog_open(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''An "open" choice runs the regular open flow (file dialog next).'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    window._dirty = False  # _confirm_discard would open a blocking modal
    path = tmp_path / "opened.bgp"
    save_project(window._project, path)

    class _StubDialog:
        def __init__(self, recent: list[str], parent: Any = None) -> None:
            self.choice = "open"
            self.recent_path = None

        def exec(self) -> int:
            return 1

    monkeypatch.setattr("brickgen.gui.app.StartDialog", _StubDialog)
    monkeypatch.setattr(QFileDialog, "getOpenFileName", lambda *a, **k: (str(path), ""))
    window.maybe_show_start_dialog()
    assert window._project_path == path
    _wait_applied(window)
    window._dirty = False


def test_maybe_show_start_dialog_recent(
    window: MainWindow, tmp_path: Path, monkeypatch: Any
) -> None:
    '''A "recent" choice loads the picked project directly.'''
    _reset_state(window)
    _isolate_settings(window, monkeypatch, tmp_path)
    window._dirty = False  # _confirm_discard would open a blocking modal
    path = tmp_path / "picked.bgp"
    save_project(window._project, path)

    class _StubDialog:
        def __init__(self, recent: list[str], parent: Any = None) -> None:
            self.choice = "recent"
            self.recent_path = str(path)

        def exec(self) -> int:
            return 1

    monkeypatch.setattr("brickgen.gui.app.StartDialog", _StubDialog)
    window.maybe_show_start_dialog()
    assert window._project_path == path
    _wait_applied(window)
    window._dirty = False


def test_maybe_show_start_dialog_initial_project_opens_file(
    tmp_path: Path, monkeypatch: Any
) -> None:
    '''argv mode: initial_project opens directly without the modal.'''
    _ensure_app()

    class _StubDialog:
        def __init__(self, recent: list[str], parent: Any = None) -> None:
            pass

        def exec(self) -> int:
            raise AssertionError("StartDialog must not be shown")

    monkeypatch.setattr("brickgen.gui.app.StartDialog", _StubDialog)
    win = MainWindow(defer_start=True)
    path = tmp_path / "p.bgp"
    save_project(win._project, path)

    win.maybe_show_start_dialog(str(path))
    assert win._generation_paused is False
    assert win._project_path == path
    assert len(win._project.blocks) == 1
    win._dirty = False
    win.close()


def test_maybe_show_start_dialog_initial_project_load_failure_falls_back(
    tmp_path: Path, monkeypatch: Any
) -> None:
    '''argv mode with an invalid file falls back to the default scene.'''
    _ensure_app()

    class _StubDialog:
        def __init__(self, recent: list[str], parent: Any = None) -> None:
            pass

        def exec(self) -> int:
            raise AssertionError("StartDialog must not be shown")

    monkeypatch.setattr("brickgen.gui.app.StartDialog", _StubDialog)

    critical_calls: list[tuple[Any, str, str]] = []

    def _record_critical(parent: Any, title: str, text: str) -> None:
        critical_calls.append((parent, title, text))
        return None  # not exec-modal

    monkeypatch.setattr("brickgen.gui.app.QMessageBox.critical", _record_critical)

    bad = tmp_path / "bad.bgp"
    bad.write_bytes(b"not a zip")

    win = MainWindow(defer_start=True)
    win.maybe_show_start_dialog(str(bad))
    assert len(critical_calls) == 1
    assert critical_calls[0][1] == "Open failed"
    assert len(win._project.blocks) == 1
    win._dirty = False
    win.close()


def test_project_path_from_argv(tmp_path: Path) -> None:
    '''_project_path_from_argv skips flags, non-existent paths; returns
    the first existing file.'''
    from brickgen.gui.app import _project_path_from_argv

    # Empty list returns None.
    assert _project_path_from_argv([]) is None

    # Flags are skipped.
    assert _project_path_from_argv(["-f"]) is None
    assert _project_path_from_argv(["/skipupdate"]) is None

    # Non-existent file is skipped.
    assert _project_path_from_argv(["missing.bgp"]) is None

    # Existing file path is returned.
    f = tmp_path / "proj.bgp"
    f.write_text("test")
    assert _project_path_from_argv([str(f)]) == str(f)

    # First existing file wins among mixed args.
    g = tmp_path / "other.bgp"
    g.write_text("other")
    result = _project_path_from_argv(["-f", str(g), str(f)])
    assert result == str(g)


def test_mark_dirty_boot_guard(window: MainWindow) -> None:
    '''_mark_dirty is a no-op while _booting is set: the boot-time piece
    sync must not flag the untouched project dirty (unsaved-changes prompt
    on close, [*] in the title).'''
    _reset_state(window)
    window._mark_clean()  # _reset_state itself dirties via the piece sync
    window._booting = True
    window._mark_dirty()
    assert window._dirty is False
    window._booting = False
    window._mark_dirty()
    assert window._dirty is True
    window._mark_clean()
    assert window._dirty is False
    assert window.isWindowModified() is False


# -------------------------------------------------------- gizmo toggle per tab


def test_view_gizmo_toggle_shared_flag(window: MainWindow) -> None:
    '''The View>Show move gizmo toggle sets the shared project flag.'''
    _reset_state(window)
    window._dirty = False

    # --- Tab 0 (planning): toggle off ---
    window._tabs.setCurrentIndex(0)
    window._act_show_gizmo.toggled.emit(False)
    assert window._project.view.show_gizmo is False
    assert window._dirty is True

    # Reset dirty for next check.
    window._dirty = False

    # --- Tab 1 (assemble): toggle off ---
    window._tabs.setCurrentIndex(1)
    window._act_show_gizmo.toggled.emit(False)
    assert window._project.view.show_gizmo is False
    assert window._dirty is True

    # Verify the shared flag persisted across tab switch.
    window._tabs.setCurrentIndex(0)
    assert window._project.view.show_gizmo is False

    # Restore defaults for other tests.
    window._tabs.setCurrentIndex(0)
    window._act_show_gizmo.toggled.emit(True)
    window._dirty = False


# -------------------------------------------------------- view cube per tab


def test_view_cube_enabled_on_all_tabs(window: MainWindow) -> None:
    '''Planning, assemble and placement viewports all show the view cube.'''
    _reset_state(window)
    window._dirty = False
    assert window._preview._view_cube is not None
    assert window._preview._view_cube.visible()
    assert window._assemble_view._view_cube is not None
    assert window._assemble_view._view_cube.visible()
    assert window._placement_view._view_cube is not None
    assert window._placement_view._view_cube.visible()
