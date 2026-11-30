'''
File:   preview_render.py
Brief:  Off-screen project-scene rendering for embedded container previews.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import io
import logging
import tempfile
from collections.abc import Mapping, Sequence
from pathlib import Path

import pyvista as pv

logger = logging.getLogger(__name__)

# Matches gui.preview.VIEWPORT_BG; duplicated because services must not
# import from the gui package.
PREVIEW_BG = "#2e3338"

# Explorer thumbnails peak at 256 px; 512 covers hi-DPI doubling.
PREVIEW_SIZE = 512


def _meta_float(meta: Mapping[str, object], key: str) -> float:
    value = meta.get(key)
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        return 0.0
    try:
        return float(value)
    except ValueError:
        return 0.0


def render_scene_png(
    meshes: Sequence[pv.PolyData | None],
    colors: Sequence[str],
    meta: Sequence[Mapping[str, object]],
    size: int = PREVIEW_SIZE,
    background: str = PREVIEW_BG,
) -> bytes | None:
    '''Render a project scene to PNG bytes with an off-screen plotter.

    Mirrors the preview-tab look (dark background, "three lights" shading,
    iso view) but renders ONLY blocks: no grid, labels, selection or gizmo.

    Args:
        meshes: One PolyData per block (``None``/empty entries are skipped).
            Meshes are expected centered at the origin, like the preview
            widget's cached scene meshes; world placement comes from *meta*.
        colors: One hex color per block, aligned with *meshes*.
        meta: One dict per block with ``pos_x``/``pos_y`` (and optional
            ``pos_z``), aligned with *meshes*.
        size: Square viewport edge in pixels.
        background: Viewport background color.

    Returns:
        PNG-encoded image bytes, or ``None`` when the scene has no geometry.

    Raises:
        Exception: Rendering failures propagate to the caller; the save
            path decides whether a project without a preview is acceptable.
    '''
    pairs: list[tuple[pv.PolyData, str, Mapping[str, object]]] = [
        (mesh, color, item)
        for mesh, color, item in zip(meshes, colors, meta, strict=True)
        if mesh is not None and mesh.n_points > 0
    ]
    if not pairs:
        return None

    plotter = pv.Plotter(off_screen=True, window_size=[size, size])
    try:
        plotter.set_background(background)  # type: ignore[arg-type]  # pyvista stub bug
        for mesh, color, item in pairs:
            # pyvista 0.49 translate() returns a copy — always assign.
            world = mesh.translate(
                (
                    _meta_float(item, 'pos_x'),
                    _meta_float(item, 'pos_y'),
                    _meta_float(item, 'pos_z'),
                )
            )
            # lighting="three lights" matches the preview shading.
            plotter.add_mesh(world, color=color, lighting='three lights')  # type: ignore[arg-type]
        # "iso" sets the orientation, reset_camera then re-fits bounds.
        plotter.camera_position = 'iso'  # type: ignore[assignment]
        plotter.reset_camera()  # type: ignore[call-arg]

        buf = io.BytesIO()
        try:
            plotter.screenshot(buf)
            return buf.getvalue()
        except TypeError:
            # Older pyvista screenshot() only accepts filesystem paths.
            with tempfile.NamedTemporaryFile(suffix='.png', delete=False) as fh:
                tmp_name = fh.name
            try:
                plotter.screenshot(tmp_name)
                return Path(tmp_name).read_bytes()
            finally:
                Path(tmp_name).unlink(missing_ok=True)
    finally:
        plotter.close()
