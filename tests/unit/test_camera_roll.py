'''
File:   test_camera_roll.py
Brief:  Regression tests: roll-free horizon invariant and ortho-snap orbit exit.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import QPoint
from PySide6.QtWidgets import QApplication

from brickgen.gui.preview import (
    BLOCK_COLOR,
    PreviewWidget,
    roll_free_view_up,
)

# vtk 9.6 numpy_support sets .shape on arrays, deprecated in numpy 2.5; the
# warning fires on every cell_data read and is a VTK-internal issue, so the
# filter must be active before preview (and thus VTK) is imported.
pytestmark = [
    pytest.mark.filterwarnings(
        "ignore:Setting the shape on a NumPy array:DeprecationWarning"
    ),
]

_W, _H = 400, 300


def _ensure_app() -> QApplication:
    '''Return the singleton QApplication, creating it if necessary.'''
    app = QApplication.instance()
    if app is None:  # pragma: no cover
        app = QApplication([])
    return app


def _cube_mesh() -> pv.PolyData:
    '''Triangulated 10x10x5 block mesh on z=0..5 with a semantic boundary.'''
    mesh = pv.Cube(x_length=10, y_length=10, z_length=5, center=(0, 0, 2.5))
    mesh = mesh.triangulate()
    parts = np.zeros(mesh.n_cells, dtype=np.int8)
    parts[0] = 1
    mesh.cell_data['part'] = parts
    return mesh


def _scene_meta(pos_x: float, pos_y: float) -> dict:
    '''Scene metadata entry of one test block.'''
    return {
        'pos_x': pos_x,
        'pos_y': pos_y,
        'half_x': 5.0,
        'half_y': 5.0,
        'top_z': 5.0,
        'quantity': 1,
    }


@contextmanager
def _preview_widget(
    meshes: list[pv.PolyData],
    meta: list[dict],
    camera: tuple[tuple[float, float, float], tuple[float, float, float]],
) -> Iterator[PreviewWidget]:
    '''A PreviewWidget with the given scene and a deterministic camera.'''
    _ensure_app()
    widget = PreviewWidget()
    widget.resize(_W, _H)
    widget.renderer.GetRenderWindow().SetSize(_W, _H)
    widget.update_scene(meshes, [BLOCK_COLOR] * len(meshes), meta)
    position, focal = camera
    cam = widget.renderer.GetActiveCamera()
    cam.SetPosition(*position)
    cam.SetFocalPoint(*focal)
    cam.SetViewUp(0, 0, 1)
    cam.SetViewAngle(30.0)
    widget.renderer.ResetCameraClippingRange()
    try:
        yield widget
    finally:
        widget.close()



# ------------------------------------------------------------------ helpers

WORLD_Z = np.array([0.0, 0.0, 1.0], dtype=np.float64)


def _roll_deg(widget: PreviewWidget) -> float:
    '''Compute the horizon roll angle (degrees, signed) of the active camera.

    Returns NaN when the view direction is parallel to world Z (pole, roll
    undefined).
    '''
    cam = widget.renderer.GetActiveCamera()
    pos = np.asarray(cam.GetPosition(), dtype=np.float64)
    focal = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
    up = np.asarray(cam.GetViewUp(), dtype=np.float64)

    view_dir = focal - pos
    vnorm = float(np.linalg.norm(view_dir))
    if vnorm < 1e-9:
        return float('nan')
    view_dir = view_dir / vnorm

    up_norm = float(np.linalg.norm(up))
    if up_norm < 1e-9:
        return float('nan')
    up = up / up_norm

    right = np.cross(view_dir, up)
    rnorm = float(np.linalg.norm(right))
    if rnorm < 1e-9:
        return float('nan')
    right = right / rnorm

    true_up = np.cross(right, view_dir)

    # Ideal roll-free up: world Z projected onto plane perpendicular to view dir.
    ideal_vec = WORLD_Z - float(np.dot(WORLD_Z, view_dir)) * view_dir
    i_norm = float(np.linalg.norm(ideal_vec))
    if i_norm < 1e-9:
        return 0.0  # pole — roll undefined, treat as zero
    ideal = ideal_vec / i_norm

    dot_val = float(np.dot(true_up, ideal))
    dot_val = max(-1.0, min(1.0, dot_val))
    angle_rad = math.acos(dot_val)
    sign = 1.0 if float(np.dot(np.cross(ideal, true_up), view_dir)) >= 0 else -1.0
    return math.degrees(angle_rad) * sign


def _apparent_zoom(widget: PreviewWidget) -> float:
    '''Return the apparent zoom (parallel scale or perspective tan-half).'''
    cam = widget.renderer.GetActiveCamera()
    if cam.GetParallelProjection():
        return cam.GetParallelScale()
    pos = np.asarray(cam.GetPosition(), dtype=np.float64)
    focal = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
    distance = float(np.linalg.norm(pos - focal))
    view_angle = cam.GetViewAngle()
    return distance * math.tan(math.radians(view_angle / 2.0))


def _inject_roll(widget: PreviewWidget) -> None:
    '''Set a deliberately rolled view up on the active camera.'''
    widget.renderer.GetActiveCamera().SetViewUp(0.3, 0.4, 0.86)


# ----------------------------------------------------------------- tests

def test_roll_free_view_up_projects_world_z() -> None:
    '''d=(-1,-1,1)/sqrt(3), current_up=[0,0,1] -> ideal = proj of Z onto perp plane.'''
    d = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    d = d / float(np.linalg.norm(d))
    current_up = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    result = roll_free_view_up(d, current_up)

    # Project world Z onto the plane perpendicular to d.
    z_dot = float(np.dot(d, WORLD_Z))
    expected = WORLD_Z - z_dot * d
    expected = expected / float(np.linalg.norm(expected))

    np.testing.assert_allclose(result, expected, atol=1e-12)
    # Result must be in the same hemisphere as current_up.
    assert float(np.dot(result, WORLD_Z)) > 0.0
    # Result is perpendicular to view_dir.
    assert abs(float(np.dot(result, d))) < 1e-12
    # Result is unit length.
    assert abs(float(np.linalg.norm(result)) - 1.0) < 1e-12


def test_roll_free_view_up_corrects_rolled_up() -> None:
    '''d = (-1,-1,1)/sqrt(3), current_up=[0.3,0.4,0.86] -> result matches ideal.'''
    d = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    d = d / float(np.linalg.norm(d))
    rolled_up = np.array([0.3, 0.4, 0.86], dtype=np.float64)
    result = roll_free_view_up(d, rolled_up)

    # Same ideal as the previous test.
    z_dot = float(np.dot(d, WORLD_Z))
    expected = WORLD_Z - z_dot * d
    expected = expected / float(np.linalg.norm(expected))

    np.testing.assert_allclose(result, expected, atol=1e-9)


def test_roll_free_view_up_flips_to_keep_hemisphere() -> None:
    '''current_up = -ideal (pointing down) -> result flips to -ideal (same hemisphere).

    The function keeps the hemisphere of current_up, so when current_up is
    already -ideal, the result stays as -ideal rather than flipping back.
    '''
    d = np.array([-1.0, -1.0, 1.0], dtype=np.float64)
    d = d / float(np.linalg.norm(d))

    z_dot = float(np.dot(d, WORLD_Z))
    ideal = WORLD_Z - z_dot * d
    ideal = ideal / float(np.linalg.norm(ideal))

    current_up = -ideal.copy()
    result = roll_free_view_up(d, current_up)

    # Result should be -ideal (same hemisphere as current_up).
    np.testing.assert_allclose(result, -ideal, atol=1e-9)
    # Hemisphere check: dot(result, current_up) >= 0.
    assert float(np.dot(result, current_up)) >= 0.0


def test_roll_free_view_up_pole_keeps_carried_up() -> None:
    '''At the pole (d=[0,0,-1]), current_up is orthogonalized but kept.'''
    d = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    current_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    result = roll_free_view_up(d, current_up)

    # At the pole, up should be unchanged (already perpendicular to d).
    np.testing.assert_allclose(result, current_up, atol=1e-9)

    # Tilted up at the pole: must be orthogonalized against view_dir.
    tilted = np.array([0.1, 1.0, 0.1], dtype=np.float64)
    result_tilted = roll_free_view_up(d, tilted)
    # Must be perpendicular to d (view direction).
    assert abs(float(np.dot(result_tilted, d))) < 1e-9
    # Must keep the same hemisphere as the input.
    assert float(np.dot(result_tilted, tilted)) > 0.0


def test_roll_free_view_up_zero_inputs_guard() -> None:
    '''Zero view_dir or zero current_up returns current_up unchanged.'''
    d = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    up = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    result = roll_free_view_up(d, up)
    np.testing.assert_array_equal(result, up)

    d2 = np.array([-1.0, 0.0, 0.0], dtype=np.float64)
    zero_up = np.array([0.0, 0.0, 0.0], dtype=np.float64)
    result2 = roll_free_view_up(d2, zero_up)
    np.testing.assert_array_equal(result2, zero_up)


def test_manual_orbit_leaves_ortho_snap() -> None:
    '''set_axis_view + orbit: exits ortho, preserves apparent zoom.'''
    with _preview_widget(
        [_cube_mesh()],
        [_scene_meta(30.0, 20.0)],
        camera=((30.0, -100.0, 20.0), (30.0, 20.0, 2.5)),
    ) as widget:
        widget.set_axis_view('x', True)
        assert widget.renderer.GetActiveCamera().GetParallelProjection()

        zoom_before = _apparent_zoom(widget)

        widget._orbit_camera(80.0, 40.0)

        # Orbit must exit ortho snap back to perspective.
        assert not widget.renderer.GetActiveCamera().GetParallelProjection()
        # Apparent zoom preserved (rel tol 1e-9).
        zoom_after = _apparent_zoom(widget)
        np.testing.assert_allclose(
            zoom_after, zoom_before, rtol=1e-9, err_msg="apparent zoom changed"
        )
        # Horizon re-leveled.
        assert abs(_roll_deg(widget)) < 0.01


def test_pan_and_axis_view_stay_ortho() -> None:
    '''Panning does not exit ortho snap; only orbit does.'''
    with _preview_widget(
        [_cube_mesh()],
        [_scene_meta(30.0, 20.0)],
        camera=((30.0, -100.0, 20.0), (30.0, 20.0, 2.5)),
    ) as widget:
        widget.set_axis_view('y', True)
        assert widget.renderer.GetActiveCamera().GetParallelProjection()

        widget._pan_camera(QPoint(200, 150), QPoint(230, 160))

        # Panning preserves ortho projection.
        assert widget.renderer.GetActiveCamera().GetParallelProjection()


def test_orbit_relevels_injected_roll() -> None:
    '''Orbit after _inject_roll re-levels the horizon.'''
    with _preview_widget(
        [_cube_mesh()],
        [_scene_meta(30.0, 20.0)],
        camera=((30.0, -100.0, 20.0), (30.0, 20.0, 2.5)),
    ) as widget:
        _inject_roll(widget)
        # Sanity check: the injected roll is visible.
        assert _roll_deg(widget) > 5.0

        widget._orbit_camera(30.0, 10.0)

        # Orbit re-levels the horizon.
        assert abs(_roll_deg(widget)) < 0.01


def test_update_scene_relevels_injected_roll() -> None:
    '''update_scene restores camera position and re-levels only the up vector.'''
    with _preview_widget(
        [_cube_mesh()],
        [_scene_meta(30.0, 20.0)],
        camera=((30.0, -100.0, 20.0), (30.0, 20.0, 2.5)),
    ) as widget:
        _inject_roll(widget)

        # Record camera state before update.
        cam = widget.renderer.GetActiveCamera()
        pos_before = np.asarray(cam.GetPosition(), dtype=np.float64)
        focal_before = np.asarray(cam.GetFocalPoint(), dtype=np.float64)

        widget.update_scene(*widget.scene_snapshot())

        # Horizon re-leveled.
        assert abs(_roll_deg(widget)) < 0.01
        # Camera position and focal point unchanged (atol 1e-9).
        pos_after = np.asarray(cam.GetPosition(), dtype=np.float64)
        focal_after = np.asarray(cam.GetFocalPoint(), dtype=np.float64)
        np.testing.assert_allclose(pos_after, pos_before, atol=1e-9)
        np.testing.assert_allclose(focal_after, focal_before, atol=1e-9)


def test_top_view_survives_update_scene() -> None:
    '''Top view (pole) survives update_scene with up=(0,1,0) and ortho stays.'''
    with _preview_widget(
        [_cube_mesh()],
        [_scene_meta(30.0, 20.0)],
        camera=((30.0, -100.0, 20.0), (30.0, 20.0, 2.5)),
    ) as widget:
        widget.set_axis_view('z', True)

        cam = widget.renderer.GetActiveCamera()
        assert cam.GetParallelProjection()

        widget.update_scene(*widget.scene_snapshot())

        # Parallel projection still on after update_scene.
        assert cam.GetParallelProjection()
        # Up vector stays (0,1,0) at the pole.
        up = np.asarray(cam.GetViewUp(), dtype=np.float64)
        np.testing.assert_allclose(up, [0.0, 1.0, 0.0], atol=1e-6)
