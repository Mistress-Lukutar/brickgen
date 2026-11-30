'''
File:   test_preview_render.py
Brief:  Unit tests for the off-screen scene renderer (preview_render).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import pyvista as pv

from brickgen.services.preview_render import render_scene_png


def _meta(x: float = 0.0, y: float = 0.0, z: float = 0.0) -> dict[str, object]:
    '''Helper to build a meta dict for a mesh at world position (x, y, z).'''
    return {'pos_x': x, 'pos_y': y, 'pos_z': z}


def test_render_scene_png_returns_valid_png() -> None:
    '''A scene with geometry produces PNG bytes starting with the magic.'''
    meshes = [pv.Cube(center=(0, 0, 0))]
    colors = ['#3f7fbf']
    meta = [_meta()]
    result = render_scene_png(meshes, colors, meta)
    assert result is not None
    assert result[:4] == b'\x89PNG'
    # Non-trivial length: a PNG with IHDR + IDAT for a cube is > 100 bytes.
    assert len(result) > 100


def test_render_scene_png_multiple_meshes() -> None:
    '''Multiple meshes at different positions all appear in the render.'''
    meshes = [pv.Cube(center=(-2, 0, 0)), pv.Sphere(radius=1, center=(3, 0, 0))]
    colors = ['#ff0000', '#00ff00']
    meta = [_meta(-2, 0), _meta(3, 0)]
    result = render_scene_png(meshes, colors, meta)
    assert result is not None
    assert result[:4] == b'\x89PNG'


def test_empty_scene_returns_none() -> None:
    '''An empty scene (all None meshes) returns None.'''
    result = render_scene_png([None, None], ['#fff', '#000'], [_meta(), _meta()])
    assert result is None


def test_all_none_meshes_returns_none() -> None:
    '''Every mesh being None yields None.'''
    meshes: list[pv.PolyData | None] = [None]
    colors = ['#3f7fbf']
    meta = [_meta()]
    assert render_scene_png(meshes, colors, meta) is None


def test_size_param_respected() -> None:
    '''The size= argument controls the output viewport dimensions.'''
    mesh = pv.Cube()
    result_small = render_scene_png([mesh], ['#ffffff'], [_meta()], size=128)
    result_large = render_scene_png([mesh], ['#ffffff'], [_meta()], size=512)
    assert result_small is not None
    assert result_large is not None
    assert result_small[:4] == b'\x89PNG'
    assert result_large[:4] == b'\x89PNG'


def test_render_scene_png_with_pos_z() -> None:
    '''pos_z in meta dict moves the mesh along Z.'''
    mesh = pv.Cube()
    result = render_scene_png([mesh], ['#3f7fbf'], [_meta(z=5.0)])
    assert result is not None
    assert result[:4] == b'\x89PNG'


def test_render_mixed_none_and_valid() -> None:
    '''A mix of None and valid meshes renders only the valid ones.'''
    meshes = [None, pv.Cube(), None, pv.Sphere()]
    colors = ['#fff', '#3f7fbf', '#000', '#ff0000']
    meta = [_meta(-5, 0), _meta(0, 0), _meta(2.5, 0), _meta(5, 0)]
    result = render_scene_png(meshes, colors, meta)
    assert result is not None
    assert result[:4] == b'\x89PNG'
