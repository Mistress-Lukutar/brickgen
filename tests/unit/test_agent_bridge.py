'''
File:   test_agent_bridge.py
Brief:  Offscreen GUI tests for the agent ToolHost bridge.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Iterator

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from brickgen.gui.ai.bridge import AgentBridge  # noqa: E402
from brickgen.gui.app import MainWindow  # noqa: E402
from brickgen.services.ai.agent.tools import build_registry  # noqa: E402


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
    '''One MainWindow for the whole module (worker spawns are expensive).'''
    _ensure_app()
    win = MainWindow()
    win.resize(1200, 760)
    win.show()
    _wait_applied(win)
    yield win
    win._dirty = False
    win._agent_engine.shutdown()
    win._jobs.close()
    win.close()


def _pump_until(window: MainWindow, condition, timeout_s: float = 60.0) -> bool:
    '''Pump Qt events until the condition holds (bridge calls need it).'''
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        QApplication.processEvents()
        if condition():
            return True
        time.sleep(0.02)
    return False


def _applied(window: MainWindow) -> bool:
    '''True once the last submitted generation landed.'''
    return not (
        window._jobs.busy_count() > 0
        or window._regen_timer.isActive()
        or window._scene_dirty
        or bool(window._dirty_epoch)
    )


@pytest.fixture
def bridge(window: MainWindow) -> AgentBridge:
    '''A fresh bridge bound to the module window.'''
    return AgentBridge(window)


def test_registry_covers_all_tools(bridge: AgentBridge) -> None:
    '''The registry exposes the expected tool names.'''
    registry = build_registry(bridge)
    expected = {
        'get_blocks',
        'add_block',
        'update_block',
        'remove_blocks',
        'set_shared_settings',
        'get_assembly',
        'place_pieces',
        'move_piece',
        'remove_pieces',
        'clear_assembly',
        'auto_place',
        'set_beds',
        'get_print_layout',
        'screenshot',
        'set_camera',
        'show_tab',
        'export_print',
        'save_project',
    }
    assert expected <= set(registry)
    destructive = {
        name for name, tool in registry.items() if tool.confirmation == 'always'
    }
    assert destructive == {'remove_blocks', 'remove_pieces', 'clear_assembly'}


def test_every_tool_executor_reaches_bridge_handler(
    window: MainWindow, bridge: AgentBridge, monkeypatch: pytest.MonkeyPatch
) -> None:
    '''Executors resolve host methods by name; a missing wrapper used to
    raise AttributeError ("internal error while running tool").'''
    registry = build_registry(bridge)
    for name, tool in registry.items():
        sentinel = {'ok': True, 'tool': name}
        monkeypatch.setattr(
            bridge,
            f'_do_{name}',
            lambda *args, _s=dict(sentinel), **kwargs: dict(_s),
        )
        results: dict = {}

        def worker(t=tool) -> None:
            results['content'] = t.executor({}, None)

        thread = threading.Thread(target=worker)
        thread.start()
        assert _pump_until(window, lambda: 'content' in results), name
        thread.join(timeout=5)
        assert not thread.is_alive(), name
        content, images = (
            results['content']
            if isinstance(results['content'], tuple)
            else (results['content'], [])
        )
        assert json.loads(content) == sentinel, name
        monkeypatch.undo()


def test_host_call_roundtrip_from_worker_thread(
    window: MainWindow, bridge: AgentBridge
) -> None:
    '''A call from a plain thread lands on the GUI thread and returns.'''
    results: dict = {}

    def worker() -> None:
        results['blocks'] = bridge.call('get_blocks')

    thread = threading.Thread(target=worker)
    thread.start()
    assert _pump_until(window, lambda: 'blocks' in results)
    thread.join(timeout=5)
    payload = results['blocks']
    assert payload['blocks']
    assert payload['blocks'][0]['cells_x'] >= 1
    assert 'summary' in payload


def test_add_update_remove_block_via_host(
    window: MainWindow, bridge: AgentBridge
) -> None:
    '''add/update/remove pass the full edit funnel and regenerate.'''
    result = bridge._do_add_block({'cells_x': 3, 'cells_y': 2, 'quantity': 2})
    assert _pump_until(window, lambda: _applied(window))
    index = result['index']
    assert window._project.blocks[index].cells_x == 3
    assert window._project.blocks[index].quantity == 2

    updated = bridge._do_update_block({'index': index, 'color': '#ff0000'})
    assert updated['updated'] == ['color']
    assert window._project.blocks[index].color == '#ff0000'
    assert _pump_until(window, lambda: _applied(window))

    removed = bridge._do_remove_blocks([index])
    assert removed['removed'] == [index]
    assert _pump_until(window, lambda: _applied(window))
    assert len(window._project.blocks) == index


def test_place_pieces_collision_refused(
    window: MainWindow, bridge: AgentBridge
) -> None:
    '''Overlapping drops are refused; free spots auto-place on the floor.'''
    placed = bridge._do_place_pieces({'block_index': 0, 'count': 2})
    assert _pump_until(window, lambda: _applied(window))
    assert len(placed['placed']) == 2
    uids = [piece['uid'] for piece in placed['placed']]

    # A second drop at the exact same spot must be refused.
    first = placed['placed'][0]
    refused = bridge._do_place_pieces(
        {
            'block_index': 0,
            'count': 1,
            'position_x': first['x'],
            'position_y': first['y'],
        }
    )
    assert 'error' in refused
    assert 'intersects' in refused['error']

    # Moving one piece exactly onto its sibling is refused too.
    second = placed['placed'][1]
    move = bridge._do_move_piece(
        {'uid': uids[0], 'position_x': second['x'], 'position_y': second['y']}
    )
    assert 'error' in move
    assert 'intersects' in move['error']
    removed = bridge._do_remove_pieces(uids=uids)
    assert sorted(removed['removed']) == sorted(uids)
    assert _pump_until(window, lambda: _applied(window))
    assert window._project.assemble.pieces == []


def test_screenshot_returns_png(window: MainWindow, bridge: AgentBridge) -> None:
    '''A screenshot of the planning scene decodes as PNG.'''
    import base64

    result = bridge._do_screenshot('planning')
    if 'error' in result:  # empty-scene edge (never here: default block)
        pytest.fail(result['error'])
    png = base64.b64decode(result['png'])
    assert png[:8] == b'\x89PNG\r\n\x1a\n'
    assert result['view'] == 'planning'


def test_camera_and_tab_control(window: MainWindow, bridge: AgentBridge) -> None:
    '''Camera presets and tab switching report their result.'''
    assert bridge._do_show_tab(1)['tab'] == 'assemble'
    assert bridge._do_set_camera('top')['camera'] == 'top'
    assert bridge._do_set_camera('fit')['camera'] == 'fit'
    assert bridge._do_show_tab(0)['tab'] == 'planning'
    assert 'error' in bridge._do_set_camera('diagonal')


def test_set_beds_and_auto_place(window: MainWindow, bridge: AgentBridge) -> None:
    '''Bed settings apply through the placement handler.'''
    result = bridge._do_set_beds({'width': 180.0, 'depth': 180.0, 'count': 2})
    assert result['beds']['width'] == 180.0
    assert result['beds']['count'] == 2
    placed = bridge._do_auto_place()
    assert placed['beds'] == [0, 1]
    # Restore defaults for the module-scoped window.
    bridge._do_set_beds({'width': 220.0, 'depth': 220.0, 'count': 1})
    assert _pump_until(window, lambda: _applied(window))


def test_turn_params_built_from_settings(window: MainWindow) -> None:
    '''_agent_turn_params reflects the configured provider/model.'''
    from brickgen.services.ai.settings_models import AiProvider, AiSettings
    from brickgen.services.app_settings import AppSettings

    window._app_settings = AppSettings(
        ai=AiSettings(
            providers=[
                AiProvider(
                    id='prov1',
                    label='Test',
                    base_url='https://api.test/v1',
                    api_key='sk',
                    models=[
                        {
                            'model_id': 'gpt-4o',
                            'supports_vision': True,
                            'max_output_tokens': 4096,
                        }
                    ],
                )
            ],
            active_provider_id='prov1',
            active_model_id='gpt-4o',
            temperature=0.4,
            reasoning_effort='low',
        )
    )
    params = window._agent_turn_params()
    assert params is not None
    assert params.endpoint.base_url == 'https://api.test/v1'
    assert params.endpoint.model_id == 'gpt-4o'
    assert params.max_tokens == 4096
    assert params.temperature == 0.4
    assert params.vision is True

    window._app_settings.ai.active_provider_id = None
    assert window._agent_turn_params() is None


def test_screenshot_waits_for_pending_rebuild(
    window: MainWindow, bridge: AgentBridge
) -> None:
    '''Screenshot during a pending rebuild settles it first (no stale grab).'''
    import base64

    result = bridge._do_add_block({'cells_x': 2, 'cells_y': 1})
    index = result['index']
    try:
        # No event pumping between the edit and the screenshot: the
        # nested-loop wait must land the rebuild job itself.
        shot = bridge._do_screenshot('planning')
        assert 'png' in shot
        png = base64.b64decode(shot['png'])
        assert png[:8] == b'\x89PNG\r\n\x1a\n'
        assert _applied(window), 'scene did not settle during the screenshot'
    finally:
        bridge._do_remove_blocks([index])
        assert _pump_until(window, lambda: _applied(window))


def test_place_pieces_partial_batch_refusal(
    window: MainWindow, bridge: AgentBridge
) -> None:
    '''A refused mid-batch drop keeps the earlier pieces, synced and dirty.'''
    settings = window._project.block_settings(0)
    step = settings.outer_length_x + 2.0
    anchor = bridge._do_place_pieces(
        {'block_index': 0, 'count': 1, 'position_x': 30.0, 'position_y': 10.0}
    )
    assert anchor['placed']
    batch = bridge._do_place_pieces(
        {
            'block_index': 0,
            'count': 2,
            'position_x': 30.0 - step,
            'position_y': 10.0,
        }
    )
    assert 'error' in batch
    assert '1 piece(s) were placed first' in batch['error']
    assert len(batch['placed']) == 1
    # The pre-refusal piece is committed to the project AND the view.
    assert len(window._project.assemble.pieces) == 2
    meshes = window._assemble_view.scene_snapshot()[0]
    assert len(meshes) == 2
    assert window._dirty, 'partial placement must mark the project dirty'
    # Cleanup for the module-scoped window.
    uids = [piece.uid for piece in window._project.assemble.pieces]
    removed = bridge._do_remove_pieces(uids=uids)
    assert sorted(removed['removed']) == sorted(uids)
    assert window._project.assemble.pieces == []
