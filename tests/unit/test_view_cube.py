'''
File:   test_view_cube.py
Brief:  Offscreen view-cube tests: face picking, axis views, hover, assemble tab.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from brickgen.gui.assemble_view import AssembleView
from brickgen.gui.placement_view import PlacementView
from brickgen.gui.preview import PreviewWidget
from brickgen.gui.view_cube import FACE_OPACITY, FACES, ViewCube, _cube_face_ray

# vtk 9.6 numpy_support sets .shape on arrays, deprecated in numpy 2.5; the
# warning fires on every cell_data read and is a VTK-internal issue, so the
# filter must be active before preview (and thus VTK) is imported. QTest
# cannot simulate a drag with the button held, so the drag helper sends a
# hand-built QMouseEvent whose classic ctor is deprecated in PySide6.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:Setting the shape on a NumPy array:DeprecationWarning"
    ),
    pytest.mark.filterwarnings(
        "ignore:Function.*QMouseEvent.*is marked as deprecated:DeprecationWarning"
    ),
]

_W, _H = 400, 300


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


def _v(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype=np.float64)


def _face_index(axis: str, positive: bool) -> int:
    '''FACES index of the face with the given axis and side.'''
    return next(
        i
        for i, spec in enumerate(FACES)
        if spec.axis == axis and spec.positive == positive
    )


def _aim(
    widget: PreviewWidget,
    position: tuple[float, float, float],
    focal: tuple[float, float, float],
    up: tuple[float, float, float],
) -> None:
    '''Deterministic camera setup (perspective, 30 deg).'''
    cam = widget.renderer.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(*up)
    cam.SetViewAngle(30.0)
    widget.renderer.ResetCameraClippingRange()


def _cube_center(widget: PreviewWidget) -> QPoint:
    '''Center of the cube viewport (Qt coordinates) after a sync.'''
    cube = widget._view_cube
    assert cube is not None
    cube.sync(widget)
    rect = cube._rect
    assert rect is not None
    return rect.center().toPoint()


@contextmanager
def _preview() -> Iterator[PreviewWidget]:
    '''A bare PreviewWidget sized like the other viewport tests.'''
    _ensure_app()
    widget = PreviewWidget()
    widget.resize(_W, _H)
    widget.renderer.GetRenderWindow().SetSize(_W, _H)
    try:
        yield widget
    finally:
        widget.close()


@contextmanager
def _assemble() -> Iterator[AssembleView]:
    '''A bare AssembleView (the cube is enabled in its constructor).'''
    _ensure_app()
    widget = AssembleView()
    widget.resize(_W, _H)
    widget.renderer.GetRenderWindow().SetSize(_W, _H)
    try:
        yield widget
    finally:
        widget.close()


@contextmanager
def _placement() -> Iterator[PlacementView]:
    '''A bare PlacementView (the cube is enabled in its constructor).'''
    _ensure_app()
    widget = PlacementView()
    widget.resize(_W, _H)
    widget.renderer.GetRenderWindow().SetSize(_W, _H)
    try:
        yield widget
    finally:
        widget.close()


def _mouse_click(widget: PreviewWidget, pos: QPoint) -> None:
    '''Press/release the left button at *pos* through the Qt handlers.'''
    QTest.mousePress(
        widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos
    )
    QTest.mouseRelease(
        widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, pos
    )


def _mouse_drag(widget: PreviewWidget, start: QPoint, end: QPoint) -> None:
    '''Press-move-release sequence (QTest cannot simulate held drags).'''
    QTest.mousePress(
        widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, start
    )
    move = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(end),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, move)
    QTest.mouseRelease(
        widget, Qt.MouseButton.LeftButton, Qt.KeyboardModifier.NoModifier, end
    )


def test_cube_face_ray_axis_signs() -> None:
    '''A ray entering from one side hits the face it points at.'''
    assert _cube_face_ray(_v(0, 0, 5), _v(0, 0, -1)) == _face_index("z", True)
    assert _cube_face_ray(_v(0, 0, -5), _v(0, 0, 1)) == _face_index("z", False)
    assert _cube_face_ray(_v(5, 0, 0), _v(-1, 0, 0)) == _face_index("x", True)
    assert _cube_face_ray(_v(-5, 0, 0), _v(1, 0, 0)) == _face_index("x", False)
    assert _cube_face_ray(_v(0, 5, 0), _v(0, -1, 0)) == _face_index("y", True)
    assert _cube_face_ray(_v(0, -5, 0), _v(0, 1, 0)) == _face_index("y", False)


def test_cube_face_ray_misses() -> None:
    '''Parallel-outside rays and cubes behind the ray produce no face.'''
    assert _cube_face_ray(_v(0, 2, 5), _v(0, 0, -1)) is None
    assert _cube_face_ray(_v(0, 0, 5), _v(0, 0, 1)) is None


@pytest.mark.parametrize(
    ("camera", "axis", "positive"),
    [
        ((0.0, 0.0, 100.0), "z", True),
        ((0.0, 0.0, -100.0), "z", False),
        ((100.0, 0.0, 0.0), "x", True),
        ((-100.0, 0.0, 0.0), "x", False),
        ((0.0, 100.0, 0.0), "y", True),
        ((0.0, -100.0, 0.0), "y", False),
    ],
)
def test_face_pick_per_axis(camera: tuple, axis: str, positive: bool) -> None:
    '''Looking straight at a face, the cube center picks exactly that face.'''
    with _preview() as widget:
        widget.enable_view_cube()
        up = (0.0, 1.0, 0.0) if axis == "z" else (0.0, 0.0, 1.0)
        _aim(widget, camera, (0.0, 0.0, 0.0), up)
        cube: ViewCube = widget._view_cube  # type: ignore[assignment]
        face = cube.face_at(widget, _cube_center(widget))
        assert face == _face_index(axis, positive)


def test_press_sets_top_ortho_view() -> None:
    '''Clicking the top face switches to a parallel top view, keeping zoom.'''
    with _preview() as widget:
        widget.enable_view_cube()
        _aim(widget, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        center = _cube_center(widget)
        _mouse_click(widget, center)
        cam = widget.renderer.GetActiveCamera()
        assert cam.GetParallelProjection()
        offset = np.asarray(cam.GetPosition()) - np.asarray(cam.GetFocalPoint())
        assert np.allclose(offset, _v(0.0, 0.0, 100.0))
        assert np.allclose(cam.GetViewUp(), _v(0.0, 1.0, 0.0))
        assert not widget._view_cube_pressed


def test_press_outside_cube_falls_through() -> None:
    '''A press off the cube keeps the ordinary viewport semantics.'''
    with _preview() as widget:
        widget.enable_view_cube()
        _aim(widget, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        _mouse_click(widget, QPoint(40, 40))
        assert not widget._view_cube_pressed
        cam = widget.renderer.GetActiveCamera()
        assert not cam.GetParallelProjection()
        assert np.allclose(np.asarray(cam.GetPosition()), _v(0.0, 0.0, 100.0))


def test_hover_highlights_face_once() -> None:
    '''The hovered face brightens once, the change is reported once.'''
    with _preview() as widget:
        widget.enable_view_cube()
        _aim(widget, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        cube: ViewCube = widget._view_cube  # type: ignore[assignment]
        center = _cube_center(widget)
        assert cube.on_hover(widget, center)
        assert not cube.on_hover(widget, center)
        face = cube._hover_face
        assert face is not None
        assert np.allclose(
            cube._face_actors[face].GetProperty().GetColor(), cube._hover_rgb[face]
        )
        assert cube.on_hover(widget, QPoint(10, 10))
        assert cube._hover_face is None
        r, g, b = cube._face_rgb[face]
        assert np.allclose(cube._face_actors[face].GetProperty().GetColor(), (r, g, b))


@pytest.mark.parametrize(
    ("axis", "positive", "offset", "up"),
    [
        ("x", True, (1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("x", False, (-1.0, 0.0, 0.0), (0.0, 0.0, 1.0)),
        ("y", True, (0.0, 1.0, 0.0), (0.0, 0.0, 1.0)),
        ("y", False, (0.0, -1.0, 0.0), (0.0, 0.0, 1.0)),
        ("z", True, (0.0, 0.0, 1.0), (0.0, 1.0, 0.0)),
        ("z", False, (0.0, 0.0, -1.0), (0.0, 1.0, 0.0)),
    ],
)
def test_set_axis_view_orthographic(
    axis: str,
    positive: bool,
    offset: tuple[float, float, float],
    up: tuple[float, float, float],
) -> None:
    '''Every axis view is parallel, axis-aligned and keeps the distance.'''
    with _preview() as widget:
        _aim(widget, (0.0, -100.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        widget.set_axis_view(axis, positive)
        cam = widget.renderer.GetActiveCamera()
        assert cam.GetParallelProjection()
        got = np.asarray(cam.GetPosition()) - np.asarray(cam.GetFocalPoint())
        assert np.allclose(got, _v(*offset) * 100.0)
        assert np.allclose(cam.GetViewUp(), _v(*up))


def test_set_axis_view_keeps_ortho_zoom() -> None:
    '''Switching ortho views preserves the parallel scale, not the first-fit.'''
    with _preview() as widget:
        widget.set_axis_view("z", True)
        cam = widget.renderer.GetActiveCamera()
        cam.SetParallelScale(20.0)
        widget.set_axis_view("x", False)
        assert math.isclose(cam.GetParallelScale(), 20.0)


def test_assemble_view_enables_cube() -> None:
    '''The assemble tab shows the cube and routes its clicks to the view.'''
    with _assemble() as widget:
        cube = widget._view_cube
        assert cube is not None and cube.visible()
        _aim(widget, (0.0, -120.0, 40.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        _mouse_click(widget, _cube_center(widget))
        cam = widget.renderer.GetActiveCamera()
        assert cam.GetParallelProjection()
        assert np.allclose(cam.GetViewUp(), _v(0.0, 0.0, 1.0))
        assert not widget._view_cube_pressed


def test_drag_on_cube_orbits_scene() -> None:
    '''An LMB drag on the cube field orbits the scene without a view snap.'''
    with _preview() as widget:
        widget.enable_view_cube()
        _aim(widget, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        center = _cube_center(widget)
        _mouse_drag(widget, center, center + QPoint(120, 60))
        cam = widget.renderer.GetActiveCamera()
        assert not cam.GetParallelProjection()
        offset = np.asarray(cam.GetPosition()) - np.asarray(cam.GetFocalPoint())
        direction = offset / float(np.linalg.norm(offset))
        assert not np.allclose(direction, _v(0.0, 0.0, 1.0))
        assert not widget._view_cube_pressed
        assert not widget._view_cube_orbit


def test_click_on_cube_slack_does_nothing() -> None:
    '''A click in the cube square but off the cube itself is just swallowed.'''
    with _preview() as widget:
        widget.enable_view_cube()
        _aim(widget, (0.0, 0.0, 100.0), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
        cube: ViewCube = widget._view_cube  # type: ignore[assignment]
        cube.sync(widget)
        rect = cube._rect
        assert rect is not None
        corner = QPoint(int(rect.left()) + 2, int(rect.top()) + 2)
        assert cube.face_at(widget, corner) is None
        _mouse_click(widget, corner)
        cam = widget.renderer.GetActiveCamera()
        assert not cam.GetParallelProjection()
        assert np.allclose(np.asarray(cam.GetPosition()), _v(0.0, 0.0, 100.0))
        assert not widget._view_cube_pressed


def test_cube_faces_are_semitransparent() -> None:
    '''Face quads blend over the scene, backfaces are culled away.'''
    with _preview() as widget:
        widget.enable_view_cube()
        cube: ViewCube = widget._view_cube  # type: ignore[assignment]
        for actor in cube._face_actors:
            prop = actor.GetProperty()
            assert math.isclose(prop.GetOpacity(), FACE_OPACITY)
            assert prop.GetBackfaceCulling()
        for actor in cube._label_actors:
            assert actor.GetProperty().GetBackfaceCulling()


def test_placement_view_enables_cube() -> None:
    '''The placement tab shows the cube and routes its clicks to the view.'''
    with _placement() as widget:
        cube = widget._view_cube
        assert cube is not None and cube.visible()
        _aim(widget, (0.0, -120.0, 40.0), (0.0, 0.0, 0.0), (0.0, 0.0, 1.0))
        _mouse_click(widget, _cube_center(widget))
        cam = widget.renderer.GetActiveCamera()
        assert cam.GetParallelProjection()
        assert np.allclose(cam.GetViewUp(), _v(0.0, 0.0, 1.0))
        assert not widget._view_cube_pressed
