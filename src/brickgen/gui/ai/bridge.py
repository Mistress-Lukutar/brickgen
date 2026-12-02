'''
File:   bridge.py
Brief:  GUI-thread bridge implementing the agent ToolHost for MainWindow.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1

The agent loop runs on a worker thread; every tool call lands here and is
marshaled to the GUI thread through a queued signal + event handoff.  All
mutations go through the canonical MainWindow funnel (_begin_edit →
mutate → dirty-mark → sync → rebuild), so agent edits behave exactly like
user edits (undoable, auto-regenerated).
'''

from __future__ import annotations

import base64
import logging
import threading
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Optional, cast

from PySide6.QtCore import (
    QBuffer,
    QEventLoop,
    QIODevice,
    QObject,
    Qt,
    QTimer,
    Signal,
    Slot,
)
from PySide6.QtGui import QImage

from brickgen.core.models import validate_settings
from brickgen.core.project import AssembledPiece, BlockInstance, PrintBedSettings
from brickgen.services import print_export
from brickgen.services.assemble_service import (
    assemble_pose_collides,
    assemble_supports,
    footprint_rects,
    offset_rects,
)
from brickgen.services.placement_service import (
    block_footprints,
    piece_dims,
    world_position,
)
from brickgen.services.preview_render import render_scene_png

if TYPE_CHECKING:  # pragma: no cover - import cycle guard
    from brickgen.gui.app import MainWindow

logger = logging.getLogger(__name__)

_TAB_NAMES = ("planning", "assemble", "placement")
_CALL_TIMEOUT_S = 300.0
_SETTLE_TIMEOUT_S = 180.0

# Geometry fields of a block the agent may pass (BlockLayout-level) plus
# the per-instance scene fields.
BLOCK_FIELDS_LIST = (
    "cells_x",
    "cells_y",
    "pins_enabled",
    "tubes_enabled",
    "excluded_cells",
    "flat_cells",
    "stud_cells",
    "sloped_cells",
    "chamfered_cells",
    "round_cells",
)
_BLOCK_VALUE_FIELDS = BLOCK_FIELDS_LIST + (
    "position_x",
    "position_y",
    "color",
    "quantity",
)
_SHARED_FIELDS = (
    "unit_size",
    "wall_thickness",
    "block_height",
    "clearance_xy",
    "clearance_z",
)

# Camera presets -> (axis, positive); iso/fit handled separately.
_CAMERA_AXIS_VIEWS: dict[str, tuple[str, bool]] = {
    "top": ("z", True),
    "bottom": ("z", False),
    "front": ("y", False),
    "back": ("y", True),
    "right": ("x", True),
    "left": ("x", False),
}


class AgentBridge(QObject):
    '''ToolHost implementation bound to a MainWindow.

    Agent-thread code calls the plain ``call``-based host methods; each
    one emits :data:`call_requested` and blocks on a threading.Event
    until the GUI-thread slot runs the corresponding ``_do_*`` handler.
    '''

    call_requested = Signal(int, str, object)

    _window: "MainWindow"

    def __init__(self, window: "MainWindow") -> None:
        '''Bind the bridge to the main window.

        Args:
            window: The MainWindow instance (imported only for typing to
                avoid the app.py import cycle at runtime).
        '''
        super().__init__(window)
        self._window = window
        self._seq = 0
        self._lock = threading.Lock()
        self._pending: dict[int, tuple[threading.Event, dict]] = {}
        self._suspended = False
        self.call_requested.connect(self._dispatch, Qt.ConnectionType.QueuedConnection)

    # ---------------------------------------------------------- dispatch

    def call(self, method: str, /, **kwargs: Any) -> dict:
        '''Run a ``_do_*`` handler on the GUI thread and wait for it.

        Args:
            method: Handler suffix (``add_block`` -> ``_do_add_block``).
            **kwargs: Handler arguments.

        Returns:
            The handler's result dict (``{"error": ...}`` on failure).

        Raises:
            RuntimeError: On timeout (GUI thread unresponsive).
        '''
        with self._lock:
            self._seq += 1
            seq = self._seq
            event = threading.Event()
            self._pending[seq] = (event, {})
        if self._suspended:
            with self._lock:
                self._pending.pop(seq, None)
            raise RuntimeError("agent bridge is suspended")
        self.call_requested.emit(seq, method, kwargs)
        if not event.wait(timeout=_CALL_TIMEOUT_S):
            with self._lock:
                self._pending.pop(seq, None)
            raise RuntimeError(f"agent call {method!r} timed out")
        with self._lock:
            box = self._pending.pop(seq, (None, {}))[1]
        return box

    def set_suspended(self, suspended: bool) -> None:
        '''Reject agent calls while the chat/project state is being swapped.

        A stopping turn can still have one call in flight; without this
        guard that call would execute against the NEW project state.
        '''
        self._suspended = suspended

    # ------------------------------------------------- ToolHost API (agent side)
    #
    # The agent-thread executors resolve these by name via getattr (see
    # services/ai/agent/tools.py _host_call). Each forwards to call(),
    # which marshals to the GUI-thread _do_* handler of the same name.

    def get_blocks(self) -> dict:
        '''ToolHost: list scene blocks.'''
        return self.call('get_blocks')

    def get_assembly(self) -> dict:
        '''ToolHost: list assembled pieces.'''
        return self.call('get_assembly')

    def get_print_layout(self) -> dict:
        '''ToolHost: print bed settings and layout.'''
        return self.call('get_print_layout')

    def add_block(self, values: dict) -> dict:
        '''ToolHost: add a block.'''
        return self.call('add_block', values=values)

    def update_block(self, values: dict) -> dict:
        '''ToolHost: update one block.'''
        return self.call('update_block', values=values)

    def remove_blocks(self, indices: list) -> dict:
        '''ToolHost: remove blocks by index.'''
        return self.call('remove_blocks', indices=indices)

    def set_shared_settings(self, values: dict) -> dict:
        '''ToolHost: change shared geometry settings.'''
        return self.call('set_shared_settings', values=values)

    def place_pieces(self, values: dict) -> dict:
        '''ToolHost: place block copies on the assembly floor.'''
        return self.call('place_pieces', values=values)

    def move_piece(self, values: dict) -> dict:
        '''ToolHost: move one assembled piece.'''
        return self.call('move_piece', values=values)

    def remove_pieces(self, uids: list) -> dict:
        '''ToolHost: remove assembled pieces by uid.'''
        return self.call('remove_pieces', uids=uids)

    def clear_assembly(self) -> dict:
        '''ToolHost: remove all assembled pieces.'''
        return self.call('clear_assembly')

    def auto_place(
        self, beds: Optional[list] = None, by_color: bool = True, even: bool = True
    ) -> dict:
        '''ToolHost: repack pieces onto print beds.'''
        return self.call('auto_place', beds=beds, by_color=by_color, even=even)

    def set_beds(self, values: dict) -> dict:
        '''ToolHost: change print bed settings.'''
        return self.call('set_beds', values=values)

    def screenshot(self, tab: str = 'current') -> dict:
        '''ToolHost: capture a tab view as base64 PNG.'''
        return self.call('screenshot', tab=tab)

    def set_camera(self, preset: str) -> dict:
        '''ToolHost: point the camera at a standard view.'''
        return self.call('set_camera', preset=preset)

    def show_tab(self, index: int) -> dict:
        '''ToolHost: switch the main window tab.'''
        return self.call('show_tab', index=index)

    def export_print(
        self,
        directory: Optional[str] = None,
        file_format: Optional[str] = None,
        per_bed: Optional[bool] = None,
    ) -> dict:
        '''ToolHost: export the print layout to files.'''
        return self.call(
            'export_print',
            directory=directory,
            file_format=file_format,
            per_bed=per_bed,
        )

    def save_project(self, path: Optional[str] = None) -> dict:
        '''ToolHost: save the current project.'''
        return self.call('save_project', path=path)

    @Slot(int, str, object)
    def _dispatch(self, seq: int, method: str, kwargs: dict) -> None:
        '''GUI-thread slot: run the handler and release the waiting agent.

        The pending entry stays owned by :meth:`call` (which pops it after
        the wait); this slot only fills the result box and sets the event.
        '''
        entry = self._pending.get(seq)
        if entry is None:
            return
        event, box = entry
        if self._suspended:
            box.clear()
            box["error"] = "agent bridge is suspended"
            event.set()
            return
        handler = getattr(self, f"_do_{method}", None)
        try:
            if handler is None:
                raise RuntimeError(f"unknown agent tool host method {method!r}")
            box.update(handler(**(kwargs or {})) or {})
        except Exception as exc:  # noqa: BLE001 - reported back to the model
            logger.exception("agent tool host call %s failed", method)
            box.clear()
            box["error"] = str(exc)
        finally:
            event.set()

    # ------------------------------------------------------------- settle

    def _settled(self) -> bool:
        '''True when no rebuild is pending or running.

        The flags live on the GUI thread: they are cleared by
        ``MainWindow._on_job_done``, which only runs while the GUI event
        loop is processing events.
        '''
        window = self._window
        return not (
            window._jobs.busy_count() > 0
            or window._regen_timer.isActive()
            or window._scene_dirty
            or bool(window._dirty_epoch)
        )

    def _wait_until(self, condition: Callable[[], bool], timeout: float) -> None:
        '''Run a nested event loop until ``condition`` holds or timeout.

        MUST run on the GUI thread (inside a ``_do_*`` handler): job
        results land through queued slots, so a plain ``time.sleep``
        poll would stall their delivery and never observe the flags
        clear.  User input events are excluded while waiting — the
        agent, not the user, drives this stretch of the session.

        Args:
            condition: GUI-thread predicate polled every 25 ms.
            timeout: Give-up time in seconds (best effort).
        '''
        if condition():
            return
        deadline = time.monotonic() + timeout
        loop = QEventLoop()
        poll = QTimer(self)
        poll.setSingleShot(False)
        poll.setInterval(25)

        def _check() -> None:
            if condition() or time.monotonic() >= deadline:
                loop.quit()

        poll.timeout.connect(_check)
        poll.start()
        try:
            loop.exec(QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        finally:
            poll.stop()

    def _wait_settled(self, timeout: float = _SETTLE_TIMEOUT_S) -> None:
        '''Wait (nested loop) until no rebuild is pending or running.'''
        self._wait_until(self._settled, timeout)

    def _snapshot_for_tab(self, index: int) -> tuple[list, list, list]:
        '''Return (meshes, colors, meta) of one tab's scene.'''
        window = self._window
        if index == 0:
            return window._preview.scene_snapshot()
        if index == 1:
            return window._assemble_view.scene_snapshot()
        return window._placement_view.scene_snapshot()

    # ---------------------------------------------------------- inspection

    def _do_get_blocks(self) -> dict:
        '''Serialize the scene blocks for the model.'''
        window = self._window
        project = window._project
        blocks = []
        for index, block in enumerate(project.blocks):
            settings = project.block_settings(index)
            blocks.append(
                {
                    "index": index,
                    "uid": block.uid,
                    "cells_x": block.cells_x,
                    "cells_y": block.cells_y,
                    "pins_enabled": block.pins_enabled,
                    "tubes_enabled": block.tubes_enabled,
                    "excluded_cells": block.excluded_cells,
                    "flat_cells": block.flat_cells,
                    "stud_cells": block.stud_cells,
                    "sloped_cells": block.sloped_cells,
                    "chamfered_cells": block.chamfered_cells,
                    "round_cells": block.round_cells,
                    "position_x": block.position_x,
                    "position_y": block.position_y,
                    "color": block.color,
                    "quantity": block.quantity,
                    "quantity_linked": block.quantity_linked,
                    "size_mm": [settings.outer_length_x, settings.outer_length_y],
                    "total_height_mm": settings.total_height,
                    "recipe": settings.recipe_name(),
                }
            )
        return {
            "shared": {
                field: getattr(project.settings, field) for field in _SHARED_FIELDS
            },
            "blocks": blocks,
            "summary": window._scene_summary(),
        }

    def _do_get_assembly(self) -> dict:
        '''Serialize the assembled pieces for the model.'''
        project = self._window._project
        pieces = []
        for piece in project.assemble.pieces:
            block_index = next(
                (i for i, b in enumerate(project.blocks) if b.uid == piece.block_uid),
                None,
            )
            settings = (
                project.block_settings(block_index) if block_index is not None else None
            )
            pieces.append(
                {
                    "uid": piece.uid,
                    "block_index": block_index,
                    "block_uid": piece.block_uid,
                    "recipe": settings.recipe_name() if settings else "?",
                    "position_x": piece.position_x,
                    "position_y": piece.position_y,
                    "position_z": piece.position_z,
                    "rot_z": piece.rot_z,
                    "flipped": piece.flipped,
                }
            )
        return {"pieces": pieces, "count": len(pieces)}

    def _do_get_print_layout(self) -> dict:
        '''Serialize beds + pieces of the print placement tab.'''
        project = self._window._project
        layout = project.print_layout
        footprints = block_footprints(project)
        pieces = []
        for index, piece in enumerate(layout.pieces):
            w, d = piece_dims(piece, footprints)
            wx, wy = world_position(piece, layout.beds)
            pieces.append(
                {
                    "index": index,
                    "uid": piece.uid,
                    "block_uid": piece.block_uid,
                    "bed": piece.bed,
                    "x": piece.position_x,
                    "y": piece.position_y,
                    "world_x": wx,
                    "world_y": wy,
                    "size_mm": [w, d],
                    "flipped": piece.flipped,
                    "rotated90": piece.rotated90,
                }
            )
        return {
            "beds": layout.beds.model_dump(),
            "pieces": pieces,
            "tools": layout.tools.model_dump(),
        }

    # ------------------------------------------------------ block editing

    def _do_add_block(self, values: dict) -> dict:
        '''Add a block through the standard edit funnel.'''
        window = self._window
        known = {k: v for k, v in values.items() if k in _BLOCK_VALUE_FIELDS}
        window._begin_edit("agent-add-block")
        dump = BlockInstance().model_dump()
        dump.update(known)
        block = BlockInstance.model_validate(dump)
        window._project.blocks.append(block)
        index = len(window._project.blocks) - 1
        if "position_x" not in known or "position_y" not in known:
            settings = window._project.block_settings(index)
            x, y = window._auto_place_position(
                settings.outer_length_x / 2, settings.outer_length_y / 2
            )
            block.position_x = x
            block.position_y = y
        window._mark_scene_dirty()
        window._mark_dirty()
        window._sync_all()
        window._on_generate()
        settings = window._project.block_settings(index)
        return {
            "index": index,
            "uid": block.uid,
            "size_mm": [settings.outer_length_x, settings.outer_length_y],
            "total_height_mm": settings.total_height,
        }

    def _do_update_block(self, values: dict) -> dict:
        '''Update one block through the standard edit funnel.'''
        window = self._window
        values = dict(values)
        index = int(values.pop("index"))
        if not 0 <= index < len(window._project.blocks):
            return {"error": f"block index {index} out of range"}
        geometry_changed = bool(set(BLOCK_FIELDS_LIST) & set(values))
        window._begin_edit("agent-update-block")
        dump = window._project.blocks[index].model_dump()
        dump.update({k: v for k, v in values.items() if k in _BLOCK_VALUE_FIELDS})
        window._project.blocks[index] = BlockInstance.model_validate(dump)
        if geometry_changed:
            window._mark_blocks_dirty([index])
        window._mark_dirty()
        window._sync_all()
        window._schedule_rebuild()
        return {"index": index, "updated": sorted(values.keys())}

    def _do_remove_blocks(self, indices: list) -> dict:
        '''Remove blocks through the standard edit funnel.'''
        window = self._window
        valid = sorted(
            {int(i) for i in indices if 0 <= int(i) < len(window._project.blocks)}
        )
        if not valid:
            return {"error": "no valid block indices"}
        removed = set(valid)
        window._begin_edit("agent-remove-blocks")
        window._project.blocks = [
            block
            for index, block in enumerate(window._project.blocks)
            if index not in removed
        ]
        window._selection = {i for i in window._selection if i not in removed}
        if window._primary is not None and window._primary in removed:
            window._primary = None
        window._mark_scene_dirty()
        window._mark_dirty()
        window._sync_all()
        window._on_generate()
        return {"removed": valid}

    def _do_set_shared_settings(self, values: dict) -> dict:
        '''Update shared geometry fields through the funnel.'''
        window = self._window
        known = {k: v for k, v in values.items() if k in _SHARED_FIELDS}
        if not known:
            return {"error": "no recognized shared settings in the request"}
        window._begin_edit("agent-shared-settings")
        dump = window._project.settings.model_dump()
        dump.update(known)
        window._project.settings = validate_settings(dump)
        window._mark_scene_dirty()
        window._mark_dirty()
        window._sync_all()
        window._on_generate()
        return {"applied": sorted(known.keys())}

    # ----------------------------------------------------------- assembly

    def _pose_valid(
        self,
        block_index: int,
        x: float,
        y: float,
        z: float,
        rot_z: int,
        flipped: bool,
        exclude_uids: set[str],
    ) -> bool:
        '''Collision check for one candidate pose (mirrors the GUI drag).'''
        window = self._window
        project = window._project
        settings = project.block_settings(block_index)
        local_rects = footprint_rects(settings, rot_z, flipped)
        world_rects = offset_rects(local_rects, x, y)
        supports = assemble_supports(project, exclude_uids=exclude_uids)
        return not assemble_pose_collides(
            supports,
            world_rects,
            z,
            settings.total_height,
            settings.block_height,
        )

    def _find_free_spot(
        self, block_index: int, rot_z: int, flipped: bool
    ) -> Optional[tuple[float, float]]:
        '''Scan a coarse floor grid for the first collision-free spot.'''
        project = self._window._project
        settings = project.block_settings(block_index)
        step = max(4.0, settings.unit_size)
        for radius in range(0, 80):
            candidates: list[tuple[float, float]] = []
            if radius == 0:
                candidates.append((0.0, 0.0))
            else:
                span = radius * step
                for i in range(-radius, radius + 1):
                    offset = -span + i * step
                    candidates.extend(
                        [
                            (offset, -span),
                            (offset, span),
                            (-span, offset),
                            (span, offset),
                        ]
                    )
            for cx, cy in candidates:
                if self._pose_valid(block_index, cx, cy, 0.0, rot_z, flipped, set()):
                    return (cx, cy)
        return None

    def _commit_partial_place(self, block_index: int) -> None:
        '''Sync the scene after a refused multi-place (partial state).

        Pieces appended before the refusal stay in the project (undo
        restores the pre-call snapshot); without this tail the assemble
        view and the dirty flag would not reflect them.
        '''
        window = self._window
        window._mark_dirty()
        window._sync_assemble()
        window._apply_linked_quantities([block_index])

    def _do_place_pieces(self, values: dict) -> dict:
        '''Place copies of a block with collision validation.'''
        window = self._window
        project = window._project
        block_index = int(values.get("block_index", -1))
        if not 0 <= block_index < len(project.blocks):
            return {"error": f"block index {block_index} out of range"}
        count = max(1, int(values.get("count", 1)))
        rot_z = int(values.get("rot_z", 0)) % 4
        flipped = bool(values.get("flipped", False))
        settings = project.block_settings(block_index)
        has_explicit = "position_x" in values or "position_y" in values
        x = float(values.get("position_x", 0.0))
        y = float(values.get("position_y", 0.0))
        z = float(values.get("position_z", 0.0))
        step = settings.outer_length_x + 2.0
        placed: list[dict] = []
        window._begin_edit("agent-place-pieces")
        for i in range(count):
            if has_explicit:
                cx, cy = x + i * step, y
            else:
                spot = self._find_free_spot(block_index, rot_z, flipped)
                if spot is None:
                    self._commit_partial_place(block_index)
                    return {
                        "error": (
                            f"no free spot found for piece {i + 1} "
                            f"({len(placed)} piece(s) were placed first)"
                        ),
                        "placed": placed,
                    }
                cx, cy = spot
            if not self._pose_valid(block_index, cx, cy, z, rot_z, flipped, set()):
                self._commit_partial_place(block_index)
                return {
                    "error": (
                        f"piece {i + 1} at ({cx:.2f}, {cy:.2f}, {z:.2f}) "
                        "intersects existing pieces; the drop was refused "
                        f"({len(placed)} piece(s) were placed first)"
                    ),
                    "placed": placed,
                }
            piece = AssembledPiece(
                block_uid=project.blocks[block_index].uid,
                position_x=cx,
                position_y=cy,
                position_z=z,
                rot_z=rot_z,
                flipped=flipped,
            )
            project.assemble.pieces.append(piece)
            placed.append({"uid": piece.uid, "x": cx, "y": cy, "z": z})
        window._mark_dirty()
        window._sync_assemble()
        window._apply_linked_quantities([block_index])
        return {"placed": placed, "count": len(placed)}

    def _do_move_piece(self, values: dict) -> dict:
        '''Move/rotate one assembled piece with collision validation.'''
        window = self._window
        project = window._project
        uid = str(values.get("uid", ""))
        piece = next((p for p in project.assemble.pieces if p.uid == uid), None)
        if piece is None:
            return {"error": f"piece {uid} not found"}
        block_index = next(
            (i for i, b in enumerate(project.blocks) if b.uid == piece.block_uid),
            None,
        )
        if block_index is None:
            return {"error": "piece references a missing block"}
        new_x = float(values.get("position_x", piece.position_x))
        new_y = float(values.get("position_y", piece.position_y))
        new_z = float(values.get("position_z", piece.position_z))
        new_rot = int(values.get("rot_z", piece.rot_z)) % 4
        new_flipped = bool(values.get("flipped", piece.flipped))
        if not self._pose_valid(
            block_index, new_x, new_y, new_z, new_rot, new_flipped, {piece.uid}
        ):
            return {"error": "the new pose intersects other pieces; move refused"}
        window._begin_edit("agent-move-piece")
        piece.position_x = new_x
        piece.position_y = new_y
        piece.position_z = new_z
        piece.rot_z = new_rot
        piece.flipped = new_flipped
        window._mark_dirty()
        window._sync_assemble()
        return {
            "uid": uid,
            "x": new_x,
            "y": new_y,
            "z": new_z,
            "rot_z": new_rot,
            "flipped": new_flipped,
        }

    def _do_remove_pieces(self, uids: list) -> dict:
        '''Remove assembled pieces by uid.'''
        window = self._window
        project = window._project
        wanted = {str(u) for u in uids}
        removed = [p.uid for p in project.assemble.pieces if p.uid in wanted]
        if not removed:
            return {"error": "no matching piece uids"}
        window._begin_edit("agent-remove-pieces")
        project.assemble.pieces = [
            p for p in project.assemble.pieces if p.uid not in wanted
        ]
        window._mark_dirty()
        window._sync_assemble()
        return {"removed": removed}

    def _do_clear_assembly(self) -> dict:
        '''Remove every assembled piece.'''
        window = self._window
        window._begin_edit("agent-clear-assembly")
        count = len(window._project.assemble.pieces)
        window._project.assemble.pieces = []
        window._mark_dirty()
        window._sync_assemble()
        return {"removed": count}

    # ----------------------------------------------------------- printing

    def _do_auto_place(
        self, beds: Optional[list] = None, by_color: bool = True, even: bool = True
    ) -> dict:
        '''Run the placement auto_place service over selected beds.'''
        window = self._window
        indices = (
            list(range(window._project.print_layout.beds.count))
            if not beds
            else [int(b) for b in beds]
        )
        window._on_placement_auto_place(indices, by_color=by_color, even=even)
        counts: dict[str, int] = {}
        for piece in window._project.print_layout.pieces:
            key = str(piece.bed)
            counts[key] = counts.get(key, 0) + 1
        return {"beds": indices, "pieces_per_bed": counts}

    def _do_set_beds(self, values: dict) -> dict:
        '''Apply new bed settings through the placement handler.'''
        window = self._window
        current = window._project.print_layout.beds.model_dump()
        current.update(
            {k: v for k, v in values.items() if k in ("width", "depth", "count", "gap")}
        )
        window._on_placement_beds_changed(PrintBedSettings.model_validate(current))
        return {"beds": window._project.print_layout.beds.model_dump()}

    # -------------------------------------------------------- scene / view

    def _do_screenshot(self, tab: str = "current") -> dict:
        '''Capture a tab's 3D view as base64 PNG.'''
        window = self._window
        self._wait_settled()
        index = (
            _TAB_NAMES.index(tab) if tab in _TAB_NAMES else window._tabs.currentIndex()
        )
        if index == window._tabs.currentIndex():
            image: QImage = window._active_preview().grabFramebuffer()
            if image is not None and not image.isNull():
                buffer = QBuffer()
                buffer.open(QIODevice.OpenModeFlag.WriteOnly)
                # NOTE: PySide6 rejects a bytes format on the QIODevice
                # overload at runtime ("wrong argument values") although the
                # stubs advertise it; a str works, hence the ignore.
                image.save(cast(QIODevice, buffer), "PNG")  # type: ignore[call-overload]
                png_bytes: bytes = bytes(buffer.data().data())
                return {
                    "png": base64.b64encode(png_bytes).decode("ascii"),
                    "mime": "image/png",
                    "width": image.width(),
                    "height": image.height(),
                    "view": _TAB_NAMES[index],
                    "live_camera": True,
                }
        meshes, colors, meta = self._snapshot_for_tab(index)
        png = render_scene_png(meshes, colors, meta)
        if not png:
            return {"error": f"the {_TAB_NAMES[index]} scene is empty"}
        return {
            "png": base64.b64encode(png).decode("ascii"),
            "mime": "image/png",
            "view": _TAB_NAMES[index],
            "live_camera": False,
        }

    def _do_set_camera(self, preset: str = "fit") -> dict:
        '''Point the active viewport camera at a standard view.

        Both iso and fit presets re-level the horizon after resetting; axis
        presets go through ``set_axis_view`` which enforces internally.
        '''
        # pyvista plotter stubs confuse mypy (wrapped property setters).
        preview: Any = self._window._active_preview()
        if preset == "iso":
            cast(Any, preview).camera_position = "iso"
            preview.reset_camera()
            preview.enforce_roll_free_view_up()
        elif preset == "fit":
            preview.reset_camera()
            preview.enforce_roll_free_view_up()
        elif preset in _CAMERA_AXIS_VIEWS:
            axis, positive = _CAMERA_AXIS_VIEWS[preset]
            preview.set_axis_view(axis, positive)
        else:
            return {"error": f"unknown camera preset {preset!r}"}
        return {"camera": preset}

    def _do_show_tab(self, index: int = 0) -> dict:
        '''Switch the central tab widget.'''
        index = int(index)
        if not 0 <= index <= 2:
            return {"error": "tab index must be 0..2"}
        self._window._tabs.setCurrentIndex(index)
        return {"tab": _TAB_NAMES[index]}

    # -------------------------------------------------------------- files

    def _do_export_print(
        self,
        directory: Optional[str] = None,
        file_format: Optional[str] = None,
        per_bed: Optional[bool] = None,
    ) -> dict:
        '''Export the print layout through the job queue (no dialogs).'''
        window = self._window
        cfg = window._project.export
        fmt = (file_format or cfg.format).upper()
        use_per_bed = cfg.per_bed_files if per_bed is None else bool(per_bed)
        folder = directory or (
            str(window._project_path.parent)
            if window._project_path
            else window._default_project_dir()
        )
        stem = window._project_path.stem if window._project_path else "brickgen-layout"
        ext = fmt.lower()
        skipped = 0
        if use_per_bed:
            bed_payloads, skipped = print_export.collect_all_beds(window._project)
            if not bed_payloads:
                return {"error": "no pieces on any bed to export"}
            beds_list = [
                {
                    "index": bed["index"],
                    "path": str(
                        Path(folder) / f"{stem}_bed{bed['index'] + 1:02d}.{ext}"
                    ),
                    "pieces": bed["pieces"],
                }
                for bed in bed_payloads
            ]
        else:
            entries, skipped = print_export.collect_world_entries(window._project)
            if not entries:
                return {"error": "no pieces to export"}
            beds_list = [
                {
                    "index": 0,
                    "path": str(Path(folder) / f"{stem}.{ext}"),
                    "pieces": entries,
                }
            ]
        payload = {
            "beds": beds_list,
            "format": fmt,
            "tolerance": cfg.tolerance,
            "angular": window._app_settings.export_angular_tolerance,
        }
        job_id = window._jobs.submit("export_print", payload)
        window._export_meta[job_id] = folder
        written = [bed["path"] for bed in beds_list]
        self._wait_jobs_drained()
        # A failed job reports through _on_job_done (dialog); verify the
        # files actually exist so the model is never told a lie.
        existing = [p for p in written if Path(p).exists()]
        if not existing:
            return {"error": "export failed (see the message box)"}
        return {"written": existing, "skipped": skipped}

    def _wait_jobs_drained(self, timeout: float = _SETTLE_TIMEOUT_S) -> None:
        '''Wait (nested loop) until the job queue has no busy tasks.'''
        self._wait_until(lambda: self._window._jobs.busy_count() == 0, timeout)

    def _do_save_project(self, path: Optional[str] = None) -> dict:
        '''Save the project (existing path, Save-As target, or default).'''
        window = self._window
        if path:
            ok = window._write_project(Path(str(path)))
        elif window._project_path is not None:
            ok = window._write_project()
        else:
            ok = window._write_project(
                Path(window._default_project_dir()) / "untitled.bgp"
            )
        if not ok:
            return {"error": "saving failed (see the message box)"}
        return {"saved": str(window._project_path)}
