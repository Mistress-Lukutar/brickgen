'''
File:   view_cube.py
Brief:  Top-right navigation view cube: colored +-X/Y/Z faces, ortho axis views.
Author: Mistress-Lukutar
Date:   2026-11-29
Version: v1.0.0
'''

from __future__ import annotations

import itertools
import math
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import vtk  # type: ignore[import-untyped]
from PySide6.QtCore import QPoint, QPointF, QRectF
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
)
from vtk.util.numpy_support import numpy_to_vtk  # type: ignore[import-untyped]

if TYPE_CHECKING:
    from brickgen.gui.preview import PreviewWidget

# On-screen size of the cube viewport and its distance from the corner, px.
CUBE_SIZE_PX = 120.0
CUBE_MARGIN_PX = 12.0
# Fraction of the viewport edge covered by the unit cube. The silhouette of
# a rotated cube reaches ~1.63 world units (projected cube diagonal), so
# anything above ~0.61 clips the corners at some orbit angles.
CUBE_FILL_FRACTION = 0.56
# Face fill opacity: the cube is a translucent overlay, the scene shows
# through it (backfaces are culled to keep the blend clean).
FACE_OPACITY = 0.7
# Distance of the cube camera from the cube center. Projection is parallel,
# so only the clipping range depends on it.
CUBE_CAMERA_DISTANCE = 6.0
# Parallel scale of the cube camera (viewport half-height in world units):
# the unit cube then spans CUBE_FILL_FRACTION of the viewport edge.
CUBE_PARALLEL_SCALE = 1.0 / CUBE_FILL_FRACTION
# Label quads sit this far above their face (world units, cube half-size 1).
LABEL_LIFT = 0.02
# Cube edge lines sit slightly outside the faces to avoid z-fighting.
EDGE_LIFT = 0.006
EDGE_WIDTH = 2.0
EDGE_COLOR = "#1a2027"
# Positive face colors reuse the app's axis palette (X red, Y green, Z blue,
# the same hues as the floor-grid axes); negative faces are darker.
FACE_POSITIVE_COLORS: dict[str, str] = {
    "x": "#d86a6a",
    "y": "#6abf83",
    "z": "#6a86d8",
}

# World unit vectors of the six face normals / label orientations.
_XP = np.array([1.0, 0.0, 0.0], dtype=np.float64)
_XN = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
_YP = np.array([0.0, 1.0, 0.0], dtype=np.float64)
_YN = np.array([0.0, -1.0, 0.0], dtype=np.float64)
_ZP = np.array([0.0, 0.0, 1.0], dtype=np.float64)
_ZN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


class _FaceSpec(NamedTuple):
    '''Geometry and color of one cube face.

    Attributes:
        axis: World axis name ('x', 'y' or 'z').
        positive: True for the positive side of the axis.
        label: Text drawn on the face texture ('+X' ... '-Z').
        normal: Outward face normal (unit world vector).
        right: Face-local right direction: what appears on the RIGHT of the
            face when the camera looks straight at it with the standard view
            up (+Y for top/bottom, +Z for side views).
        up: Face-local up direction (same convention as *right*).
        color: Face fill hex color.
    '''

    axis: str
    positive: bool
    label: str
    normal: np.ndarray
    right: np.ndarray
    up: np.ndarray
    color: str


def _face_specs() -> tuple[_FaceSpec, ...]:
    '''The six face specs, ordered ``axis*2 + (0 if positive else 1)``.

    The right/up pairs keep every label upright in its straight-on view:
    top/bottom faces read with +Y up, side faces with +Z up.
    '''
    layout = (
        ("x", True, _XP, _YP, _ZP),
        ("x", False, _XN, _YN, _ZP),
        ("y", True, _YP, _XN, _ZP),
        ("y", False, _YN, _XP, _ZP),
        ("z", True, _ZP, _XP, _YP),
        ("z", False, _ZN, _XN, _YP),
    )
    specs: list[_FaceSpec] = []
    for axis, positive, normal, right, up in layout:
        base = FACE_POSITIVE_COLORS[axis]
        color = base if positive else QColor(base).darker(165).name()
        sign = "+" if positive else "-"
        specs.append(
            _FaceSpec(axis, positive, f"{sign}{axis.upper()}", normal, right, up, color)
        )
    return tuple(specs)


# Index encoding: face index = axis_index*2 + (0 when positive, 1 when negative).
FACES: tuple[_FaceSpec, ...] = _face_specs()


def _cube_face_ray(origin: np.ndarray, direction: np.ndarray) -> int | None:
    '''FACES index of the unit-cube face first entered by the ray, or None.

    Analytic slab intersection with the cube ``[-1, 1]^3``. The origin is
    the ray start on the near plane, so it always lies outside the cube and
    every hit enters through a face.

    Args:
        origin: Ray origin (3-vector).
        direction: Ray direction (any length).

    Returns:
        Index into :data:`FACES`, or None when the ray misses the cube.
    '''
    tmin = -math.inf
    tmax = math.inf
    axis_hit = -1
    for a in range(3):
        o = float(origin[a])
        d = float(direction[a])
        if abs(d) < 1e-12:
            if o < -1.0 or o > 1.0:  # parallel to this slab and outside it
                return None
            continue
        inv = 1.0 / d
        t1 = (-1.0 - o) * inv
        t2 = (1.0 - o) * inv
        t_lo, t_hi = (t1, t2) if t1 <= t2 else (t2, t1)
        if t_lo > tmin:
            tmin = t_lo
            axis_hit = a
        if t_hi < tmax:
            tmax = t_hi
        if tmin > tmax:
            return None
    if tmax < 0.0 or axis_hit < 0:  # cube behind the ray / origin inside it
        return None
    # Moving toward +axis enters through the negative face and vice versa.
    return axis_hit * 2 + (0 if direction[axis_hit] < 0.0 else 1)


def _quad_poly(
    center: np.ndarray, right: np.ndarray, up: np.ndarray, half: float
) -> vtk.vtkPolyData:
    '''One quad centered on *center*, spanning ±right*half / ±up*half.

    Texture coordinates map the lower-left corner to (0, 0) and the upper-
    right one to (1, 1), so textures follow the given right/up orientation.
    '''
    corners = np.asarray(
        [
            center - right * half - up * half,
            center + right * half - up * half,
            center + right * half + up * half,
            center - right * half + up * half,
        ],
        dtype=np.float64,
    )
    tcoords = np.asarray([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
    poly = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(corners, deep=True))
    poly.SetPoints(points)
    poly.GetPointData().SetTCoords(numpy_to_vtk(tcoords, deep=True))
    cells = vtk.vtkCellArray()
    cells.InsertNextCell(4)
    for index in range(4):
        cells.InsertCellPoint(index)
    poly.SetPolys(cells)
    return poly


def _cube_edge_lines(half: float) -> vtk.vtkPolyData:
    '''Line mesh of the 12 cube edges (corners at ±half on every axis).'''
    corners = np.asarray(
        list(itertools.product((-half, half), repeat=3)), dtype=np.float64
    )
    pairs = [
        (i, j)
        for i in range(8)
        for j in range(i + 1, 8)
        if int(np.count_nonzero(np.abs(corners[i] - corners[j]) > 1e-9)) == 1
    ]
    poly = vtk.vtkPolyData()
    points = vtk.vtkPoints()
    points.SetData(numpy_to_vtk(corners, deep=True))
    poly.SetPoints(points)
    cells = vtk.vtkCellArray()
    for i, j in pairs:
        cells.InsertNextCell(2)
        cells.InsertCellPoint(i)
        cells.InsertCellPoint(j)
    poly.SetLines(cells)
    return poly


def _label_texture(label: str, buffers: list[np.ndarray]) -> vtk.vtkTexture:
    '''RGBA texture with the axis label: white glyphs over a dark rim.

    Args:
        label: Text to render (e.g. ``'+X'``).
        buffers: Keeps the pixel buffers alive (VTK references them).

    Returns:
        The finished texture (256x256 RGBA, interpolated).
    '''
    size = 256
    image = QImage(size, size, QImage.Format.Format_RGBA8888)
    image.fill(QColor(0, 0, 0, 0))
    painter = QPainter(image)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    font = QFont()
    font.setBold(True)
    font.setPixelSize(int(size * 0.36))
    metrics = QFontMetricsF(font)
    x = (size - metrics.horizontalAdvance(label)) / 2.0
    baseline = (size + metrics.ascent() - metrics.descent()) / 2.0
    path = QPainterPath()
    path.addText(QPointF(x, baseline), font, label)
    painter.setPen(QPen(QColor(20, 24, 30, 210), 8.0))
    painter.setBrush(QBrush(QColor(255, 255, 255, 245)))
    painter.drawPath(path)
    painter.end()

    # PySide6 returns a memoryview over the full image buffer here.
    raw = np.frombuffer(image.constBits(), dtype=np.uint8).reshape(
        image.height(), image.bytesPerLine() // 4, 4
    )[:, :size]
    # VTK textures sample bottom-up; QImage stores rows top-down.
    data = np.ascontiguousarray(np.flipud(raw).reshape(-1, 4))
    buffers.append(data)
    image_data = vtk.vtkImageData()
    image_data.SetDimensions(size, size, 1)
    image_data.GetPointData().SetScalars(
        numpy_to_vtk(data, deep=True, array_type=vtk.VTK_UNSIGNED_CHAR)
    )
    texture = vtk.vtkTexture()
    texture.SetInputData(image_data)
    texture.InterpolateOn()
    return texture


def _rgb_of(hex_color: str) -> tuple[float, float, float]:
    '''RGB floats (0..1) of a hex color string.'''
    color = QColor(hex_color)
    return (color.redF(), color.greenF(), color.blueF())


def _rgb_lighter(rgb: tuple[float, float, float]) -> tuple[float, float, float]:
    '''Hover variant of *rgb*: the same hue, noticeably lighter.'''
    color = QColor.fromRgbF(*rgb).lighter(125)
    return (color.redF(), color.greenF(), color.blueF())


class ViewCube:
    '''Navigation cube mirroring the scene orientation in the top-right corner.

    Six colored, labeled faces (+X..-Z) live on a dedicated layer-1 renderer
    whose viewport is a fixed-size square in the widget's top-right corner.
    The cube camera copies the main camera's orientation on every render and
    on main-camera modifications (the observer also covers the native VTK
    interaction paths, e.g. the right-button zoom), so the cube always
    repeats the scene rotation. Clicking a face snaps the main camera to an
    orthographic view straight down that face's axis (via
    :meth:`PreviewWidget.set_axis_view`); the hovered face brightens.

    The cube geometry is a unit cube (half-size 1) in the cube viewport's
    own world. Face picking is pure analytic ray/slab math through the cube
    camera (always parallel), so no VTK picking can steal or leak clicks and
    the whole mapping stays unit-testable without a GL context.

    Input model: the whole viewport square is the cube's input field. An
    LMB press there is captured; a release without a real drag snaps the
    ortho view of the face under the cursor, and a drag orbits the whole
    scene (turntable, identical to the MMB orbit). Faces are translucent
    with backface culling, so the scene shows through the cube.
    '''

    def __init__(self) -> None:
        '''Create an unattached, hidden cube (see :meth:`attach`).'''
        self._visible = False
        self._attached = False
        self._view: PreviewWidget | None = None
        self._renderer: vtk.vtkRenderer | None = None
        self._camera: vtk.vtkCamera | None = None
        self._face_actors: list[Any] = []
        self._label_actors: list[Any] = []
        self._edge_actor: Any = None
        self._face_rgb: list[tuple[float, float, float]] = []
        self._hover_rgb: list[tuple[float, float, float]] = []
        self._hover_face: int | None = None
        self._rect: QRectF | None = None
        self._observed_camera: Any = None
        self._camera_tag: int | None = None
        self._texture_buffers: list[np.ndarray] = []

    # ------------------------------------------------------------- lifecycle
    def attach(self, view: "PreviewWidget") -> None:
        '''Create the cube renderer and actors on *view* (once).

        The renderer sits on layer 1 (keeps the scene pixels, clears the
        depth buffer, so the cube never occludes behind blocks) and is
        non-interactive: mouse events keep reaching the base renderer.

        Args:
            view: The preview widget owning the render window.
        '''
        if self._attached:
            return
        window = view.render_window
        assert window is not None  # QtInteractor creates it in __init__
        window.SetNumberOfLayers(max(window.GetNumberOfLayers(), 2))
        renderer = vtk.vtkRenderer()
        renderer.SetLayer(1)
        renderer.SetPreserveColorBuffer(True)
        renderer.SetInteractive(False)
        window.AddRenderer(renderer)
        camera = vtk.vtkCamera()
        camera.SetParallelProjection(True)
        camera.SetParallelScale(CUBE_PARALLEL_SCALE)
        renderer.SetActiveCamera(camera)
        self._build_actors(renderer)
        self._renderer = renderer
        self._camera = camera
        self._view = view
        self._attach_camera_observer(view)
        self._attached = True

    def _build_actors(self, renderer: vtk.vtkRenderer) -> None:
        '''Build the face, label and edge actors (called once from attach).'''
        for spec in FACES:
            center = spec.normal  # face center sits on the unit cube surface
            rgb = _rgb_of(spec.color)
            face_actor = self._surface_actor(
                _quad_poly(center, spec.right, spec.up, 1.0), rgb
            )
            face_prop = face_actor.GetProperty()
            face_prop.SetOpacity(FACE_OPACITY)
            face_prop.SetBackfaceCulling(True)
            renderer.AddActor(face_actor)
            self._face_actors.append(face_actor)
            self._face_rgb.append(rgb)
            self._hover_rgb.append(_rgb_lighter(rgb))
            label_actor = self._surface_actor(
                _quad_poly(center + spec.normal * LABEL_LIFT, spec.right, spec.up, 1.0),
                (1.0, 1.0, 1.0),
            )
            # The mirrored label on the far side must not show through the
            # translucent cube: only the label facing the camera is drawn.
            label_actor.GetProperty().SetBackfaceCulling(True)
            label_actor.SetTexture(_label_texture(spec.label, self._texture_buffers))
            renderer.AddActor(label_actor)
            self._label_actors.append(label_actor)
        edge_actor = self._surface_actor(
            _cube_edge_lines(1.0 + EDGE_LIFT), _rgb_of(EDGE_COLOR)
        )
        edge_actor.GetProperty().SetLineWidth(EDGE_WIDTH)
        renderer.AddActor(edge_actor)
        self._edge_actor = edge_actor

    def _surface_actor(
        self, poly: vtk.vtkPolyData, rgb: tuple[float, float, float]
    ) -> Any:
        '''Plain VTK actor (outside the plotter bookkeeping) for *poly*.'''
        mapper = vtk.vtkPolyDataMapper()
        mapper.SetInputData(poly)
        mapper.ScalarVisibilityOff()
        actor = vtk.vtkActor()
        actor.SetMapper(mapper)
        prop = actor.GetProperty()
        prop.SetColor(*rgb)
        prop.LightingOff()
        actor.SetPickable(False)
        return actor

    def set_visible(self, visible: bool) -> None:
        '''Show or hide every cube actor (the renderer stays installed).

        Args:
            visible: True to show the cube.
        '''
        self._visible = bool(visible)
        for actor in [*self._face_actors, *self._label_actors]:
            actor.SetVisibility(self._visible)
        if self._edge_actor is not None:
            self._edge_actor.SetVisibility(self._visible)
        if not visible:
            self._set_hover_face(None)

    def visible(self) -> bool:
        '''True while the cube is shown.'''
        return self._visible

    def contains(self, view: "PreviewWidget", pos: QPoint) -> bool:
        '''True when *pos* lies inside the cube viewport square.

        The whole square is the cube's input field: presses there orbit the
        scene on drag and never reach the scene beneath.

        Args:
            view: The preview widget (for the current widget size).
            pos: Cursor position in Qt widget coordinates.

        Returns:
            True when the point is inside the cube field.
        '''
        if not self._visible:
            return False
        self.sync(view)
        rect = self._rect
        return rect is not None and rect.contains(QPointF(pos))

    def clear_hover(self) -> None:
        '''Drop the hover highlight (e.g. when a drag starts).'''
        self._set_hover_face(None)

    # ------------------------------------------------------------ camera sync
    def _attach_camera_observer(self, view: "PreviewWidget") -> None:
        '''Watch the main camera for orientation changes (re-attach on swap).'''
        camera = view.renderer.GetActiveCamera()
        if camera is self._observed_camera:
            return
        if self._observed_camera is not None and self._camera_tag is not None:
            try:
                self._observed_camera.RemoveObserver(self._camera_tag)
            except Exception:  # noqa: BLE001 - camera may be destroyed already
                pass
        self._observed_camera = camera
        self._camera_tag = camera.AddObserver(
            vtk.vtkCommand.ModifiedEvent, self._on_camera_modified
        )

    def _on_camera_modified(self, *_args: Any) -> None:
        '''Main camera moved (native VTK path): refresh before the redraw.'''
        view = self._view
        if view is not None and self._visible:
            self.sync(view)

    def sync(self, view: "PreviewWidget") -> None:
        '''Mirror the main camera orientation and refresh the viewport rect.

        Runs before every render (from the view's render override) and on
        every main-camera modification; performs no rendering itself, so it
        is safe inside observers and event handlers.

        Args:
            view: The preview widget driving the main camera.
        '''
        if not self._visible or self._renderer is None or self._camera is None:
            return
        self._attach_camera_observer(view)
        width = max(view.width(), 1)
        height = max(view.height(), 1)
        size = max(min(CUBE_SIZE_PX, width * 0.5, height * 0.5), 48.0)
        margin = CUBE_MARGIN_PX
        self._renderer.SetViewport(
            (width - margin - size) / width,
            (height - margin - size) / height,
            1.0 - margin / width,
            1.0 - margin / height,
        )
        self._rect = QRectF(width - margin - size, margin, size, size)
        camera = view.renderer.GetActiveCamera()
        position = np.asarray(camera.GetPosition(), dtype=np.float64)
        focal = np.asarray(camera.GetFocalPoint(), dtype=np.float64)
        up = np.asarray(camera.GetViewUp(), dtype=np.float64)
        # The cube camera sits on the SAME side as the main camera (offset
        # from the focal point), so the cube shows the face facing the user.
        offset = position - focal
        norm = float(np.linalg.norm(offset))
        if norm < 1e-12:  # pragma: no cover - degenerate zoom, keep the last one
            offset = _ZN
        else:
            offset = offset / norm
        cube_camera = self._camera
        cube_camera.SetFocalPoint(0.0, 0.0, 0.0)
        cube_camera.SetPosition(*(offset * CUBE_CAMERA_DISTANCE))
        cube_camera.SetViewUp(*up)
        cube_camera.SetParallelScale(CUBE_PARALLEL_SCALE)
        self._renderer.ResetCameraClippingRange()

    # ----------------------------------------------------------- interaction
    def face_at(self, view: "PreviewWidget", pos: QPoint) -> int | None:
        '''FACES index under the Qt cursor position, or None off the cube.

        Args:
            view: The preview widget (for the current widget size).
            pos: Cursor position in Qt widget coordinates.

        Returns:
            Index into :data:`FACES`, or None when the cursor is outside the
            cube viewport or the ray misses the cube.
        '''
        if not self._visible or self._camera is None:
            return None
        self.sync(view)
        rect = self._rect
        if rect is None or not rect.contains(QPointF(pos)):
            return None
        position = np.asarray(self._camera.GetPosition(), dtype=np.float64)
        focal = np.asarray(self._camera.GetFocalPoint(), dtype=np.float64)
        up = np.asarray(self._camera.GetViewUp(), dtype=np.float64)
        direction = focal - position
        norm = float(np.linalg.norm(direction))
        if norm < 1e-12:  # pragma: no cover - degenerate camera
            return None
        direction = direction / norm
        right = np.cross(direction, up)
        right_norm = float(np.linalg.norm(right))
        if right_norm < 1e-9:  # pragma: no cover - up parallel to the view
            return None
        right = right / right_norm
        up_v = np.cross(right, direction)
        # Pixel offset within the square viewport -> world offset on the view
        # plane (parallel projection: the ray direction is the view direction).
        ndc_x = (pos.x() - rect.center().x()) / (rect.width() / 2.0)
        ndc_y = (rect.center().y() - pos.y()) / (rect.height() / 2.0)
        half_h = float(self._camera.GetParallelScale())
        half_w = half_h * (rect.width() / max(rect.height(), 1.0))
        origin = position + right * (ndc_x * half_w) + up_v * (ndc_y * half_h)
        return _cube_face_ray(origin, direction)

    def on_press(self, view: "PreviewWidget", pos: QPoint) -> bool:
        '''Snap the camera to the face under *pos*; True when a face was hit.

        Args:
            view: The preview widget driving the cameras.
            pos: Cursor position in Qt widget coordinates.

        Returns:
            True when the point landed on a cube face: the view changed and
            the caller must consume the event.
        '''
        face = self.face_at(view, pos)
        if face is None:
            return False
        spec = FACES[face]
        view.set_axis_view(spec.axis, spec.positive)
        return True

    def on_hover(self, view: "PreviewWidget", pos: QPoint) -> bool:
        '''Brighten the hovered face; True when the highlight changed.

        Args:
            view: The preview widget driving the cameras.
            pos: Cursor position in Qt widget coordinates.

        Returns:
            True when the highlight state changed (the caller should render).
        '''
        if not self._visible:
            return False
        face = self.face_at(view, pos)
        if face == self._hover_face:
            return False
        self._set_hover_face(face)
        return True

    def _set_hover_face(self, face: int | None) -> None:
        '''Restore the previous face color and lighten the hovered one.'''
        previous = self._hover_face
        if previous is not None and previous < len(self._face_actors):
            r, g, b = self._face_rgb[previous]
            self._face_actors[previous].GetProperty().SetColor(r, g, b)
        self._hover_face = face
        if face is not None and face < len(self._face_actors):
            r, g, b = self._hover_rgb[face]
            self._face_actors[face].GetProperty().SetColor(r, g, b)
