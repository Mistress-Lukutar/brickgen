'''
File:   test_chat_engine.py
Brief:  Offscreen tests for the ChatEngine thread + event signal bridge.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.1.1
'''

from __future__ import annotations

import os
import time

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')

import pytest  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from brickgen.gui.ai.engine import ChatEngine  # noqa: E402
from brickgen.services.ai.agent import service as agent_service_module  # noqa: E402
from brickgen.services.ai.agent.base import ToolDef  # noqa: E402
from brickgen.services.ai.agent.service import AgentService, TurnParams  # noqa: E402
from brickgen.services.ai.chat_models import ChatBook  # noqa: E402
from brickgen.services.ai.llm.types import (  # noqa: E402
    AiProtocol,
    Endpoint,
    StopReason,
    TextDelta,
    ToolCall,
    ToolCallsReady,
    TurnComplete,
)


class FakeClient:
    '''Scripted LLM client (one event list per stream_chat call).'''

    def __init__(self, scripts: list[list[object]]) -> None:
        self.scripts = list(scripts)
        self.requests: list = []

    async def stream_chat(self, request):
        self.requests.append(request)
        for event in self.scripts.pop(0):
            yield event

    async def fetch_models(self, base_url, api_key):
        return []


def _params() -> TurnParams:
    return TurnParams(
        endpoint=Endpoint(
            'https://api.example.com/v1', 'k', 'm1', AiProtocol.OPENAI_COMPATIBLE
        )
    )


def _pump(app: QApplication, condition, timeout_s: float = 30.0) -> bool:
    '''Pump Qt events until the condition holds (queued signals).'''
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        app.processEvents()
        if condition():
            return True
        time.sleep(0.01)
    return False


def test_engine_runs_turn_and_emits_events(monkeypatch: pytest.MonkeyPatch) -> None:
    '''A full turn streams token/turn_done events through the signal.'''
    app = QApplication.instance() or QApplication([])
    fake = FakeClient(
        [[TextDelta('Hi there'), TurnComplete(StopReason.END_TURN, 3, 5)]]
    )
    monkeypatch.setattr(agent_service_module, 'get_llm_client', lambda protocol: fake)
    service = AgentService(registry={})
    engine = ChatEngine(service)
    engine.start()
    try:
        book = ChatBook()
        conversation = book.create_conversation()

        events: list[tuple[str, dict]] = []
        finished: list[str] = []
        engine.event_received.connect(
            lambda name, payload: events.append((name, payload))
        )
        engine.turn_finished.connect(finished.append)

        engine.run_turn(book, conversation.id, 'Hello', _params())
        assert _pump(app, lambda: bool(finished))
        assert finished == ['done']
        assert [name for name, _ in events] == ['assistant_start', 'token', 'turn_done']
        assert [m.role for m in conversation.active_messages()] == ['user', 'assistant']
        assert engine.busy is False
    finally:
        engine.shutdown()


def test_engine_tool_turn_with_bridge_stub(monkeypatch: pytest.MonkeyPatch) -> None:
    '''A tool call flows through the registry and back to the model.'''
    app = QApplication.instance() or QApplication([])

    class StubHost:
        def get_blocks(self) -> dict:
            return {'blocks': [{'index': 0}]}

    fake = FakeClient(
        [
            [ToolCallsReady([ToolCall('c1', 'get_blocks', '{}')])],
            [TurnComplete(StopReason.END_TURN, 1, 2)],
        ]
    )
    monkeypatch.setattr(agent_service_module, 'get_llm_client', lambda protocol: fake)
    service = AgentService(
        registry={
            'get_blocks': ToolDef(
                name='get_blocks',
                description='d',
                parameters_json_schema={'type': 'object'},
                executor=lambda args, ctx: str(ctx.host.get_blocks()),
            )
        }
    )
    engine = ChatEngine(service)
    engine.start()
    try:
        book = ChatBook()
        conversation = book.create_conversation()
        events: list[tuple[str, dict]] = []
        finished: list[str] = []
        engine.event_received.connect(
            lambda name, payload: events.append((name, payload))
        )
        engine.turn_finished.connect(finished.append)

        # The host must be callable from the agent thread: hand the engine
        # a service whose ToolContext carries the stub.
        import brickgen.services.ai.agent.service as sm

        def _patched(tool, arguments):
            result = tool.executor(arguments, type('Ctx', (), {'host': StubHost()})())
            if isinstance(result, tuple) and len(result) == 2:
                return result
            return str(result), []

        monkeypatch.setattr(sm.AgentService, '_run_executor', staticmethod(_patched))

        engine.run_turn(book, conversation.id, 'Check', _params())
        assert _pump(app, lambda: bool(finished))

        names = [name for name, _ in events]
        assert names == [
            'assistant_start',
            'tool_start',
            'tool_result',
            'assistant_start',
            'turn_done',
        ]
        tool_result = events[2][1]
        assert "'blocks'" in tool_result['content']
    finally:
        engine.shutdown()


def test_engine_busy_rejects_second_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    '''A second run_turn while busy raises BusyError.'''
    app = QApplication.instance() or QApplication([])
    from brickgen.services.ai.agent.service import BusyError

    class SlowClient:
        async def stream_chat(self, request):
            import asyncio

            await asyncio.sleep(5)
            yield TurnComplete(StopReason.END_TURN)
            return

        async def fetch_models(self, base_url, api_key):
            return []

    monkeypatch.setattr(
        agent_service_module, 'get_llm_client', lambda protocol: SlowClient()
    )
    engine = ChatEngine(AgentService(registry={}))
    engine.start()
    try:
        book = ChatBook()
        conversation = book.create_conversation()
        engine.run_turn(book, conversation.id, 'one', _params())
        assert _pump(app, lambda: engine.busy)
        with pytest.raises(BusyError):
            engine.run_turn(book, conversation.id, 'two', _params())
        engine.stop()
        assert _pump(app, lambda: not engine.busy, timeout_s=10)
    finally:
        engine.shutdown()


def test_engine_unknown_conversation_reports_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    '''Service errors surface as an error event + turn_finished("error").'''
    app = QApplication.instance() or QApplication([])
    monkeypatch.setattr(
        agent_service_module, 'get_llm_client', lambda protocol: FakeClient([])
    )
    engine = ChatEngine(AgentService(registry={}))
    engine.start()
    try:
        book = ChatBook()
        events: list[tuple[str, dict]] = []
        finished: list[str] = []
        engine.event_received.connect(
            lambda name, payload: events.append((name, payload))
        )
        engine.turn_finished.connect(finished.append)
        engine.run_turn(book, 'missing', 'Hello', _params())
        assert _pump(app, lambda: bool(finished))
        assert finished == ['error']
        assert events[0][0] == 'error'
        assert 'not found' in events[0][1]['message']
    finally:
        engine.shutdown()
