'''
File:   move_gizmo.py
Brief:  Screen-fixed axis-arrow move gizmo (XY on planning/placement, XYZ on assemble).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING, Any

import numpy as np
import pyvista as pv
import vtk  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from brickgen.gui.preview import PreviewWidget

# On-screen size of the gizmo: each arrow spans this many device pixels,
# regardless of zoom (Blender-style screen-space overlay).
GIZMO_SIZE_PX = 120.0
# Capture radius around an arrow in pixels: the cursor's screen-space
# distance to the projected arrow segment under which a press grabs it.
GIZMO_GRAB_PX = 16.0
# Arrow proportions, fractions of the unit arm length.
GIZMO_HEAD_FRACTION = 0.26
GIZMO_SHAFT_RADIUS = 0.03
GIZMO_HEAD_RADIUS = 0.085


class MoveGizmo:
    '''Screen-fixed arrow-cross gizmo for axis-constrained drag movement.

    Builds thin *unit-length* arrow meshes (shaft + cone head) for each
    active axis and renders them on a dedicated overlay renderer
    (render-window layer 1) that preserves the scene's color buffer but
    clears the depth buffer — the arrows draw on top of the blocks and are
    never occluded by them. Every render the actors are uniformly scaled
    from the camera projection so the cross keeps a constant on-screen
    size (:data:`GIZMO_SIZE_PX`) at any zoom.

    Axis capture is pure screen-space math: the cursor's pixel distance to
    each arrow's projected segment decides the hit. No VTK picking is
    involved, so scene blocks in front of an arrow can never steal the
    click and overlapping arrows resolve to the visually nearest one.

    The gizmo is built around the world origin; actor positions place it
    at the selection center.

    Attributes:
        _axes: Ordered list of active axis names ('x', 'y', optionally 'z').
        _colors: Copy of the axis-color mapping passed to the constructor.
        _vectors: Copy of the axis-unit-vector mapping passed to the
            constructor.
        _actors: Actor handle per axis name (plain ``vtkActor`` objects on
            the overlay renderer, outside the plotter's scene bookkeeping).
        _visible: Current visibility state.
        _overlay: The layer-1 overlay renderer (created lazily on attach).
        _center: Current gizmo anchor in world coordinates.
        _scale: Current world length (mm) of one unit arm.
    '''

    def __init__(
        self,
        active_axes: Iterable[str],
        axis_colors: Mapping[str, str],
        axis_vectors: Mapping[str, np.ndarray],
    ) -> None:
        '''Create a gizmo for the given axes.

        Args:
            active_axes: Axis names to draw arrows for (e.g. ``['x', 'y']``).
            axis_colors: Mapping of axis name to hex color string.
            axis_vectors: Mapping of axis name to unit vector array.
        '''
        self._axes = [a for a in ("x", "y", "z") if a in set(active_axes)]
        self._colors = dict(axis_colors)
        self._vectors = {k: v.copy() for k, v in axis_vectors.items()}
        self._actors: dict[str, Any] = {}
        self._visible = False
        self._meshes: dict[str, pv.PolyData] = {}
        self._overlay: vtk.vtkRenderer | None = None
        self._center = np.zeros(3, dtype=np.float64)
        self._scale = 1.0

    def build(self) -> None:
        '''Build the per-axis unit arrow meshes (idempotent).

        Each arrow spans exactly 1.0 along its axis from the origin: a
        cylinder shaft plus a cone head. The world arm length comes from
        the per-frame uniform actor scale (:meth:`update_view_scale`), so
        the geometry never rebuilds.

        This method does NOT touch actors; the view owns adding/removing
        (so rebuild works through the view's batching).
        '''
        if self._meshes:
            return
        for axis in self._axes:
            u = self._vectors[axis]
            head_len = GIZMO_HEAD_FRACTION
            shaft_len = 1.0 - head_len
            # Shaft: cylinder from the origin along the axis direction.
            shaft = pv.Cylinder(
                center=u * (shaft_len / 2.0),
                direction=u,
                height=shaft_len,
                radius=GIZMO_SHAFT_RADIUS,
            )
            # Head: cone extending past the shaft tip.
            head = pv.Cone(
                center=u * (shaft_len + head_len / 2.0),
                direction=u,
                height=head_len,
                radius=GIZMO_HEAD_RADIUS,
            )
            self._meshes[axis] = pv.merge([shaft, head])

    def meshes(self) -> dict[str, pv.PolyData]:
        '''Return the current arrow PolyData per axis.

        Returns:
            Dict mapping axis name to its ``pv.PolyData`` mesh.
        '''
        return self._meshes

    def add_actors(self, view: "PreviewWidget") -> None:
        '''Add gizmo actors to *view*'s overlay renderer.

        The arrows are plain VTK actors on the layer-1 renderer (see
        :meth:`_ensure_overlay`); they never enter the plotter's scene
        bookkeeping, so scene picks cannot land on them.

        Args:
            view: The preview widget to attach actors to.
        '''
        overlay = self._ensure_overlay(view)
        for axis in self._axes:
            mesh = self._meshes.get(axis)
            if mesh is None:
                continue
            mapper = vtk.vtkPolyDataMapper()
            mapper.SetInputData(mesh)
            actor = vtk.vtkActor()
            actor.SetMapper(mapper)
            r, g, b = pv.Color(self._colors[axis])[:3]
            actor.GetProperty().SetColor(r, g, b)
            actor.GetProperty().LightingOff()
            actor.SetPickable(False)
            actor.SetPosition(*self._center)
            actor.SetScale(self._scale, self._scale, self._scale)
            actor.SetVisibility(self._visible)
            overlay.AddActor(actor)
            self._actors[axis] = actor

    def remove_actors(self, view: "PreviewWidget") -> None:
        '''Remove all gizmo actors from *view*'s overlay renderer.

        Args:
            view: The preview widget the actors were attached to.
        '''
        if self._overlay is not None:
            for actor in list(self._actors.values()):
                try:
                    self._overlay.RemoveActor(actor)
                except Exception:  # noqa: BLE001 - may already be detached
                    pass
        self._actors.clear()

    def _ensure_overlay(self, view: "PreviewWidget") -> vtk.vtkRenderer:
        '''Create (once) and return the layer-1 overlay renderer of *view*.

        The overlay keeps the already-rendered scene pixels of layer 0 but
        clears the depth buffer, so everything on it draws over the blocks.
        It is non-interactive: mouse events keep poking the base renderer.

        Args:
            view: The preview widget owning the render window.

        Returns:
            The overlay renderer (shared across rebuilds).
        '''
        if self._overlay is None:
            window = view.render_window
            assert window is not None  # QtInteractor creates it in __init__
            window.SetNumberOfLayers(max(window.GetNumberOfLayers(), 2))
            overlay = vtk.vtkRenderer()
            overlay.SetLayer(1)
            overlay.SetPreserveColorBuffer(True)
            overlay.SetInteractive(False)
            window.AddRenderer(overlay)
            self._overlay = overlay
        return self._overlay

    def place(self, center: np.ndarray) -> None:
        '''Move every gizmo actor to *center*.

        The arrows are built around the world origin; the actor position
        IS the gizmo center.

        Args:
            center: ``(x, y, z)`` world coordinates for the gizmo center
                (``np.ndarray`` of shape ``(3,)``).
        '''
        self._center = np.asarray(center, dtype=np.float64).copy()
        for actor in self._actors.values():
            actor.SetPosition(*self._center)

    def update_view_scale(self, view: "PreviewWidget") -> None:
        '''Rescale the arrows so the cross keeps its on-screen size.

        Computes the world height of one screen pixel at the gizmo center
        from the active camera (parallel or perspective projection) and
        applies it as a uniform actor scale, so ``GIZMO_SIZE_PX`` pixels
        of screen space map onto one unit arm at any zoom. Also re-shares
        the base renderer's camera with the overlay renderer (camera
        resets may replace the camera object).

        Args:
            view: The preview widget driving the camera.
        '''
        if not self._actors or self._overlay is None:
            return
        try:
            renderer = view.renderer
            camera = renderer.GetActiveCamera()
            if camera is None:  # pragma: no cover - camera always exists
                return
            self._overlay.SetActiveCamera(camera)
            height_px = max(view.size().height(), 1)
            if camera.GetParallelProjection():
                world_height = 2.0 * camera.GetParallelScale()
            else:
                position = np.asarray(camera.GetPosition(), dtype=np.float64)
                distance = float(np.linalg.norm(self._center - position))
                if distance < 1e-9:  # pragma: no cover - degenerate zoom
                    distance = float(
                        np.linalg.norm(
                            np.asarray(camera.GetFocalPoint(), dtype=np.float64)
                            - position
                        )
                    )
                world_height = (
                    2.0 * distance * math.tan(math.radians(camera.GetViewAngle() * 0.5))
                )
            scale = GIZMO_SIZE_PX * world_height / height_px
            if not math.isfinite(scale) or scale <= 0.0:  # pragma: no cover
                return
            self._scale = scale
            for actor in self._actors.values():
                actor.SetScale(scale, scale, scale)
        except Exception:  # noqa: BLE001 - keep the last scale on transient errors
            pass

    def set_visible(self, visible: bool) -> None:
        '''Set the visibility of all gizmo actors.

        Args:
            visible: True to show the gizmo arrows.
        '''
        self._visible = visible
        for actor in self._actors.values():
            actor.SetVisibility(visible)

    def visible(self) -> bool:
        '''Current visibility state of the gizmo.

        Returns:
            True if the gizmo is currently visible.
        '''
        return self._visible

    def pick_axis(self, view: "PreviewWidget", pos: Any) -> str | None:
        '''Screen-space capture: nearest arrow segment under *pos*.

        Projects each arrow (center → tip) to display coordinates and
        measures the cursor's pixel distance to every segment; the nearest
        axis wins when it is within :data:`GIZMO_GRAB_PX`. Because the
        projection goes through the base renderer's camera, arrows behind
        the camera (degenerate depth) are skipped.

        Args:
            view: The preview widget (for display-coord conversion).
            pos: Cursor position in Qt widget coordinates.

        Returns:
            Axis name ('x', 'y', or 'z') of the closest arrow, or None.
        '''
        if not self._actors:
            return None
        x, y = view._to_display(pos)  # noqa: SLF001 - internal method
        best_axis: str | None = None
        best_distance = GIZMO_GRAB_PX
        for axis in self._axes:
            segment = self._arrow_display_segment(view.renderer, axis)
            if segment is None:
                continue
            distance = _point_segment_distance(x, y, segment[0], segment[1])
            if distance < best_distance:
                best_distance = distance
                best_axis = axis
        return best_axis

    def _arrow_display_segment(
        self, renderer: Any, axis: str
    ) -> tuple[np.ndarray, np.ndarray] | None:
        '''Display-coordinates endpoints of one arrow (VTK y-up space).

        Args:
            renderer: The base renderer (shares the camera with the overlay).
            axis: Axis name to project.

        Returns:
            ``(start, end)`` 2D display-coordinate arrays, or None when the
            projection is degenerate (renderer not ready / behind camera).
        '''
        try:
            start = self._project(renderer, self._center)
            tip = self._center + self._vectors[axis] * self._scale
            end = self._project(renderer, tip)
        except Exception:  # noqa: BLE001 - renderer not realized yet
            return None
        if start is None or end is None:
            return None
        return (start, end)

    @staticmethod
    def _project(renderer: Any, point: np.ndarray) -> np.ndarray | None:
        '''Project a world point to 2D display coordinates.

        Args:
            renderer: The renderer whose camera performs the projection.
            point: World coordinates (``np.ndarray`` of shape ``(3,)``).

        Returns:
            ``(x, y)`` display coordinates, or None when the point is
            behind the near plane or the projection is degenerate.
        '''
        renderer.SetWorldPoint(float(point[0]), float(point[1]), float(point[2]), 1.0)
        renderer.WorldToDisplay()
        dx, dy, dz = (float(v) for v in renderer.GetDisplayPoint()[:3])
        if not (math.isfinite(dx) and math.isfinite(dy)):
            return None
        if not 0.0 <= dz <= 1.0:
            return None  # behind a clipping plane: projection is meaningless
        return np.array([dx, dy], dtype=np.float64)


def _point_segment_distance(
    x: float, y: float, start: np.ndarray, end: np.ndarray
) -> float:
    '''Euclidean pixel distance from (x, y) to the segment start→end.

    Args:
        x: Cursor display x.
        y: Cursor display y.
        start: Segment start (2D display coordinates).
        end: Segment end (2D display coordinates).

    Returns:
        Distance in pixels (clamped to the segment, not the infinite line).
    '''
    sx, sy = float(start[0]), float(start[1])
    ex, ey = float(end[0]), float(end[1])
    dx, dy = ex - sx, ey - sy
    length_sq = dx * dx + dy * dy
    if length_sq < 1e-12:  # degenerate (end-on) arrow: distance to the point
        return math.hypot(x - sx, y - sy)
    t = ((x - sx) * dx + (y - sy) * dy) / length_sq
    t = min(max(t, 0.0), 1.0)
    return math.hypot(x - (sx + t * dx), y - (sy + t * dy))
