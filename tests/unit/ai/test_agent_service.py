'''
File:   test_agent_service.py
Brief:  Unit tests for the agent loop (fake LLM client injection).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import pytest

from brickgen.services.ai.agent import service as agent_service_module
from brickgen.services.ai.agent.base import CONFIRM_ALWAYS, ToolDef, ToolError
from brickgen.services.ai.agent.service import (
    AgentService,
    ConfirmationError,
    TurnParams,
)
from brickgen.services.ai.chat_models import ChatBook
from brickgen.services.ai.llm.types import (
    AiProtocol,
    Endpoint,
    ImagePart,
    StopReason,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallsReady,
    ToolResult,
    TurnComplete,
)


class FakeClient:
    '''Scripted LLM client: pops one event list per stream_chat call.'''

    def __init__(self, scripts: list[list[object]]) -> None:
        self.scripts = list(scripts)
        self.requests: list = []

    async def stream_chat(self, request):
        self.requests.append(request)
        for event in self.scripts.pop(0):
            yield event

    async def fetch_models(self, base_url, api_key):
        return []


def _params(vision: bool = False) -> TurnParams:
    return TurnParams(
        endpoint=Endpoint(
            "https://api.example.com/v1", "k", "m1", AiProtocol.OPENAI_COMPATIBLE
        ),
        temperature=0.3,
        vision=vision,
    )


def _stop() -> TurnComplete:
    return TurnComplete(StopReason.END_TURN, 5, 7)


@pytest.fixture
def book() -> ChatBook:
    chatbook = ChatBook()
    chatbook.create_conversation()
    return chatbook


def _make_service(
    monkeypatch, fake: FakeClient, registry: dict[str, ToolDef]
) -> AgentService:
    monkeypatch.setattr(agent_service_module, "get_llm_client", lambda protocol: fake)
    return AgentService(registry=registry)


async def _collect(gen) -> list[tuple[str, dict]]:
    return [event async for event in gen]


async def test_text_turn_persists_messages(book, monkeypatch) -> None:
    '''A plain text turn stores the user and assistant messages.'''
    fake = FakeClient([[TextDelta("Hello!"), _stop()]])
    service = _make_service(monkeypatch, fake, {})
    events = await _collect(
        service.run_message_turn(book, book.conversations[0].id, "Hi", _params())
    )
    assert events == [
        ("token", {"text": "Hello!"}),
        (
            "turn_done",
            {
                "stop_reason": "end_turn",
                "usage": {"input_tokens": 5, "output_tokens": 7},
            },
        ),
    ]
    conversation = book.conversations[0]
    assert [m.role for m in conversation.active_messages()] == ["user", "assistant"]
    assert conversation.active_messages()[1].parts[0]["text"] == "Hello!"


async def test_tool_call_loop_then_completion(book, monkeypatch) -> None:
    '''A tool call round-trip continues the loop until a plain stop.'''
    calls = []

    def executor(args, ctx):
        calls.append(args)
        return "scene has 1 block"

    registry = {
        "get_blocks": ToolDef(
            name="get_blocks",
            description="d",
            parameters_json_schema={"type": "object"},
            executor=executor,
        )
    }
    fake = FakeClient(
        [
            [
                ToolCallsReady(
                    tool_calls=[ToolCall("c1", "get_blocks", '{"index": 0}')],
                    text="Checking.",
                )
            ],
            [TextDelta("Done."), _stop()],
        ]
    )
    service = _make_service(monkeypatch, fake, registry)
    events = await _collect(
        service.run_message_turn(book, book.conversations[0].id, "Look", _params())
    )
    names = [name for name, _payload in events]
    assert names == ["tool_start", "tool_result", "token", "turn_done"]
    assert calls == [{"index": 0}]

    conversation = book.conversations[0]
    roles = [m.role for m in conversation.active_messages()]
    assert roles == ["user", "assistant", "tool", "assistant"]
    # The request of the second iteration replays the tool result.
    second_request = fake.requests[1]
    flat = [part for turn in second_request.turns for part in turn.parts]
    assert any(isinstance(part, ToolResult) for part in flat)


async def test_destructive_tool_pauses_until_confirmed(book, monkeypatch) -> None:
    '''A confirmation="always" tool pauses; approval resumes execution.'''
    executed = []

    def executor(args, ctx):
        executed.append(args)
        return "removed"

    registry = {
        "remove_blocks": ToolDef(
            name="remove_blocks",
            description="d",
            parameters_json_schema={"type": "object"},
            executor=executor,
            confirmation=CONFIRM_ALWAYS,
        )
    }
    fake = FakeClient(
        [
            [ToolCallsReady([ToolCall("c1", "remove_blocks", '{"index": 0}')])],
            [TextDelta("Done."), _stop()],
        ]
    )
    service = _make_service(monkeypatch, fake, registry)
    conversation = book.conversations[0]
    events = await _collect(
        service.run_message_turn(book, conversation.id, "rm", _params())
    )
    assert [name for name, _ in events] == ["tool_start", "tool_confirm"]
    assert executed == []
    pending = service.pending_confirmation(conversation.id)
    assert pending is not None and pending.tool_name == "remove_blocks"

    events = await _collect(
        service.resume_tool_decision(
            book, conversation.id, pending.request_id, _params(), approved=True
        )
    )
    assert [name for name, _ in events][-1] == "turn_done"
    assert executed == [{"index": 0}]
    assert service.pending_confirmation(conversation.id) is None


async def test_denied_confirmation_feeds_error_result(book, monkeypatch) -> None:
    '''Denial stores an error tool_result and lets the model continue.'''

    def executor(args, ctx):
        raise AssertionError("must not run after denial")

    registry = {
        "remove_blocks": ToolDef(
            name="remove_blocks",
            description="d",
            parameters_json_schema={"type": "object"},
            executor=executor,
            confirmation=CONFIRM_ALWAYS,
        )
    }
    fake = FakeClient(
        [
            [ToolCallsReady([ToolCall("c1", "remove_blocks", "{}")])],
            [TextDelta("Understood."), _stop()],
        ]
    )
    service = _make_service(monkeypatch, fake, registry)
    conversation = book.conversations[0]
    await _collect(service.run_message_turn(book, conversation.id, "rm", _params()))
    pending = service.pending_confirmation(conversation.id)
    events = await _collect(
        service.resume_tool_decision(
            book, conversation.id, pending.request_id, _params(), approved=False
        )
    )
    denied = [payload for name, payload in events if name == "tool_result"][0]
    assert denied["is_error"] is True
    assert "denied" in denied["content"]
    # The replayed history carries the denial as an error ToolResult.
    tool_parts = [
        part
        for turn in fake.requests[1].turns
        for part in turn.parts
        if isinstance(part, ToolResult)
    ]
    assert tool_parts[0].is_error is True


async def test_unknown_confirmation_raises(book, monkeypatch) -> None:
    '''Resuming a bogus request id raises ConfirmationError.'''
    service = AgentService(registry={})
    with pytest.raises(ConfirmationError):
        await _collect(
            service.resume_tool_decision(
                book, book.conversations[0].id, "bogus", _params(), approved=True
            )
        )


async def test_unanswered_tool_call_becomes_synthetic_error(book, monkeypatch) -> None:
    '''Replay answers dangling tool_calls with a synthetic error result.'''
    conversation = book.conversations[0]
    conversation.add_message("user", [{"type": "text", "text": "go"}])
    conversation.add_message(
        "assistant",
        [
            {
                "type": "tool_call",
                "call_id": "gone",
                "name": "get_blocks",
                "arguments": {},
            }
        ],
    )
    fake = FakeClient([[_stop()]])
    service = _make_service(monkeypatch, fake, {})
    await _collect(
        service.run_message_turn(
            book, conversation.id, "again", _params(), edit_of_message_id=None
        )
    )
    flat = [part for turn in fake.requests[0].turns for part in turn.parts]
    orphan = [
        part for part in flat if isinstance(part, ToolResult) and part.call_id == "gone"
    ]
    assert orphan and orphan[0].is_error is True
    assert "expired" in orphan[0].content


async def test_screenshot_images_hydrate_on_replay(book, monkeypatch) -> None:
    '''Executor images ride the tool result and replay as ImageParts.'''

    def executor(args, ctx):
        return ("captured", [ImagePart("image/png", "QUFB")])

    registry = {
        "screenshot": ToolDef(
            name="screenshot",
            description="d",
            parameters_json_schema={"type": "object"},
            executor=executor,
        )
    }
    fake = FakeClient(
        [
            [ToolCallsReady([ToolCall("c1", "screenshot", "{}")])],
            [_stop()],
            [TextDelta("ok"), _stop()],
        ]
    )
    service = _make_service(monkeypatch, fake, registry)
    conversation = book.conversations[0]
    await _collect(
        service.run_message_turn(book, conversation.id, "shot", _params(vision=True))
    )
    part = conversation.active_messages()[2].parts[0]
    assert part["images"] == ["img0"]
    flat = [p for turn in fake.requests[1].turns for p in turn.parts]
    # Tool-result images ride INSIDE the ToolResult.images list.
    images = [
        img for part in flat if isinstance(part, ToolResult) for img in part.images
    ]
    assert any(img.data_b64 == "QUFB" for img in images)

    # A new turn clears the hydrated bytes: replay degrades to a note.
    await _collect(service.run_message_turn(book, conversation.id, "again", _params()))
    flat = [p for turn in fake.requests[2].turns for p in turn.parts]
    notes = [
        p for p in flat if isinstance(p, TextPart) and "no longer available" in p.text
    ]
    assert notes


async def test_edit_branches_as_sibling(book, monkeypatch) -> None:
    '''An edit creates a sibling user version instead of chaining.'''
    fake = FakeClient(
        [[TextDelta("v2 answer"), _stop()], [TextDelta("v1 answer"), _stop()]]
    )
    service = _make_service(monkeypatch, fake, {})
    conversation = book.conversations[0]
    original = conversation.add_message("user", [{"type": "text", "text": "v1"}])
    await _collect(service.run_message_turn(book, conversation.id, "v1", _params()))
    await _collect(
        service.run_message_turn(
            book,
            conversation.id,
            "v2",
            _params(),
            edit_of_message_id=original.id,
        )
    )
    versions = conversation.user_versions(original)
    assert [m.parts[0]["text"] for m in versions] == ["v1", "v2"]
    assert conversation.active_messages()[0].parts[0]["text"] == "v2"


async def test_executor_error_becomes_error_result(book, monkeypatch) -> None:
    '''ToolError and unexpected exceptions both degrade to error results.'''

    def bad(args, ctx):
        raise ToolError("cannot do that")

    def worse(args, ctx):
        raise RuntimeError("boom")

    registry = {
        "bad": ToolDef("bad", "d", {"type": "object"}, bad),
        "worse": ToolDef("worse", "d", {"type": "object"}, worse),
    }
    fake = FakeClient(
        [
            [
                ToolCallsReady(
                    [
                        ToolCall("c1", "bad", "{}"),
                        ToolCall("c2", "worse", "{}"),
                        ToolCall("c3", "missing_tool", "{}"),
                    ]
                )
            ],
            [_stop()],
        ]
    )
    service = _make_service(monkeypatch, fake, registry)
    events = await _collect(
        service.run_message_turn(book, book.conversations[0].id, "go", _params())
    )
    results = [payload for name, payload in events if name == "tool_result"]
    assert len(results) == 3
    assert all(item["is_error"] for item in results)
    assert "cannot do that" in results[0]["content"]
    assert "internal error" in results[1]["content"]
    assert "unknown tool" in results[2]["content"]
