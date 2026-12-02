'''
File:   service.py
Brief:  Agent loop: streams from the LLM, executes tools, manages history.
Author: Mistress-Lukutar
Date:   2026-12-02
Version: v1.2.0

Port of the synth-gallery ``AiChatService`` loop, bound to the project
chat tree (``services.ai.chat_models``) instead of a database.  The loop
is an async generator yielding ``(event_name, payload)`` tuples:
``assistant_start`` / ``token`` / ``reasoning`` / ``tool_start`` /
``tool_result`` / ``tool_confirm`` / ``turn_done`` / ``error``.
Reasoning deltas are accumulated per iteration and persisted as a
``{"type": "reasoning"}`` part (display-only; skipped by replay).
'''

from __future__ import annotations

import asyncio
import json
import logging
import time
import uuid
from dataclasses import dataclass
from typing import Any, AsyncIterator, Callable, Optional

from brickgen.services.ai.agent.base import (
    CONFIRM_ALWAYS,
    PendingConfirmation,
    ToolContext,
    ToolDef,
    ToolError,
)
from brickgen.services.ai.chat_models import ChatBook, Conversation
from brickgen.services.ai.llm import get_llm_client
from brickgen.services.ai.llm.types import (
    ChatRequest,
    Endpoint,
    ImagePart,
    ReasoningDelta,
    StopReason,
    StreamError,
    TextDelta,
    TextPart,
    ToolCall,
    ToolCallsReady,
    ToolResult,
    ToolSpec,
    Turn,
    TurnComplete,
)

logger = logging.getLogger(__name__)

SYSTEM_PROMPT_HEADER = """\
You are the BrickGen assistant, an agent embedded in the BrickGen desktop
application for parametric stud blocks (LEGO-like building bricks). You
inspect and manipulate the currently open project exclusively through the
provided tools.

Scene conventions:
- Units are millimeters. Blocks are centered on the origin: position_x/y
  is the block CENTER, z=0 is the floor.
- A block footprint is cells_x x cells_y cells of `unit_size` mm each
  (1..64 cells per axis). Total height = block_height plus a stud on top
  when studs are enabled.
- Per-cell features use [ix, iy] pairs (0-based, ix = column, iy = row):
  excluded_cells (removed), flat_cells, stud_cells, round_cells, and
  sloped_cells ([ix, iy, side, rise], side in +X/-X/+Y/-Y), chamfered_cells
  ([ix, iy, side] on the bottom rim).
- Colors are "#rrggbb" hex strings. Quantities are per-block counts.
- Geometry edits rebuild the 3D preview automatically; call screenshot to
  verify what the scene looks like afterwards.
- Assembled pieces are placed on the Assemble tab: position_z is the height
  of the piece BOTTOM; stacking on another piece's studs works by setting
  position_z to the support's stack_top.
"""

SYSTEM_PROMPT_FOOTER = """\
House rules:
- Inspect the scene (get_blocks / get_assembly) before mutating it.
- You may issue several INDEPENDENT tool calls in a single response
  (parallel calls); do so whenever the calls do not depend on each
  other instead of one call at a time — it is much faster. Calls that
  depend on earlier results must wait for those results.
- Make one coherent change at a time and verify with screenshot when it
  matters visually.
- Destructive tools ask the user for confirmation; if the user denies an
  action, do not retry it without asking first.
- Answer concisely; use markdown for formatting.
"""


class ChatServiceError(Exception):
    '''Base class for agent-service errors surfaced to the UI.'''


class BusyError(ChatServiceError):
    '''A turn is already running for this service.'''


class ConversationNotFoundError(ChatServiceError):
    '''Unknown conversation id.'''


class MessageNotFoundError(ChatServiceError):
    '''Unknown target message id for an edit/retry.'''


class ConfirmationError(ChatServiceError):
    '''Unknown or expired confirmation request.'''


@dataclass
class TurnParams:
    '''Everything needed to talk to the provider for one turn.'''

    endpoint: Endpoint
    temperature: float = 0.7
    max_tokens: Optional[int] = None
    reasoning_style: Optional[str] = None
    reasoning: Optional[str] = None
    # Whether the active model accepts images (screenshots).  When False,
    # tool-result images degrade to a note in the tool content.
    vision: bool = False


@dataclass
class AgentService:
    '''The agent loop over a project-bound ChatBook.

    The registry maps tool names to ToolDefs; ``now`` is injectable for
    tests.  One service instance serves one running turn at a time (the
    GUI engine enforces this).
    '''

    registry: dict[str, ToolDef]
    now: Callable[[], float] = time.time
    MAX_TOOL_ITERATIONS: int = 255
    TOOL_RESULT_LIMIT: int = 16000
    CONFIRMATION_TTL_S: float = 1800.0

    def __post_init__(self) -> None:
        self._pending: dict[str, PendingConfirmation] = {}
        # (conversation_id, call_id) -> {image_key: (mime_type, b64)}:
        # screenshot bytes live here for replay; only keys are persisted.
        self._turn_images: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
        self._vision_enabled = False

    # ------------------------------------------------------------- prompts

    def _build_system_prompt(self) -> str:
        '''House prompt: identity, conventions, tool-conditional hints.'''
        lines = [SYSTEM_PROMPT_HEADER, "Available tools:"]
        for tool in self.registry.values():
            hint = f" - {tool.name}: {tool.prompt_hint}" if tool.prompt_hint else ""
            lines.append(f" - {tool.name}: {tool.description}{hint}")
        lines.append("")
        lines.append(SYSTEM_PROMPT_FOOTER)
        return "\n".join(lines)

    def _tool_specs(self) -> list[ToolSpec]:
        '''Advertise every registered tool to the model.'''
        return [
            ToolSpec(
                name=tool.name,
                description=tool.description,
                parameters_json_schema=tool.parameters_json_schema,
            )
            for tool in self.registry.values()
        ]

    # --------------------------------------------------------------- turns

    async def run_message_turn(
        self,
        book: ChatBook,
        conversation_id: str,
        text: str,
        params: TurnParams,
        edit_of_message_id: Optional[str] = None,
    ) -> AsyncIterator[tuple[str, dict]]:
        '''Run one user-message turn, yielding ``(event, payload)`` tuples.

        With ``edit_of_message_id`` the turn is an edit/retry of an earlier
        user message: the new message branches off that message's parent
        (a sibling version) and becomes the active branch; paused
        confirmation requests of the conversation are dropped.
        '''
        conversation = self._require_conversation(book, conversation_id)
        self._purge_expired_confirmations()
        self._drop_pending_for(conversation_id)
        parent_id: Any = conversation.active_leaf_id
        if edit_of_message_id is not None:
            original = conversation.message(edit_of_message_id)
            if original is None or original.role != "user":
                raise MessageNotFoundError(f"message {edit_of_message_id} not found")
            parent_id = original.parent_id
        conversation.add_message("user", [{"type": "text", "text": text}], parent_id)
        self._clear_turn_images(conversation_id)
        async for event in self._run_llm_loop(book, conversation_id, params):
            yield event

    async def resume_tool_decision(
        self,
        book: ChatBook,
        conversation_id: str,
        request_id: str,
        params: TurnParams,
        approved: bool,
        always_allow: bool = False,
    ) -> AsyncIterator[tuple[str, dict]]:
        '''Resolve a tool confirmation and continue the paused turn.

        On approval the confirmed call (plus the rest of its batch) is
        executed; on denial the model receives an error result.  With
        ``always_allow`` the tool runs without confirmation for the rest
        of this session.
        '''
        conversation = self._require_conversation(book, conversation_id)
        self._purge_expired_confirmations()
        confirmation = self._pending.pop(request_id, None)
        if confirmation is None or confirmation.conversation_id != conversation_id:
            raise ConfirmationError(f"confirmation {request_id} not found")

        calls: list[ToolCall] = []
        if approved:
            calls.append(
                ToolCall(
                    call_id=confirmation.call_id,
                    name=confirmation.tool_name,
                    arguments_json=confirmation.arguments_json,
                )
            )
        else:
            content = (
                "User denied this action. Do not retry it without "
                "asking the user first."
            )
            conversation.add_message(
                "tool",
                [
                    self._tool_result_part(
                        confirmation.call_id,
                        confirmation.tool_name,
                        content,
                        is_error=True,
                    )
                ],
            )
            yield (
                "tool_result",
                {
                    "call_id": confirmation.call_id,
                    "name": confirmation.tool_name,
                    "content": content,
                    "is_error": True,
                },
            )
        calls.extend(
            ToolCall(
                call_id=stored["call_id"],
                name=stored["name"],
                arguments_json=stored["arguments_json"],
            )
            for stored in confirmation.remaining_calls
        )

        if calls:
            always_allowed: set[tuple[str, str]] = set()
            if approved and always_allow:
                always_allowed.add((conversation_id, confirmation.tool_name))
            batch = ToolCallsReady(tool_calls=calls, text="")
            paused = False
            async for event in self._execute_tool_calls(
                conversation,
                batch,
                resume_call_id=confirmation.call_id if approved else None,
                always_allowed=frozenset(always_allowed),
            ):
                if event[0] == "tool_confirm":
                    paused = True
                yield event
            if paused:
                return

        async for event in self._run_llm_loop(book, conversation_id, params):
            yield event

    # ----------------------------------------------------------- main loop

    async def _run_llm_loop(
        self,
        book: ChatBook,
        conversation_id: str,
        params: TurnParams,
    ) -> AsyncIterator[tuple[str, dict]]:
        '''Stream from the LLM and execute tools until the turn ends.'''
        conversation = self._require_conversation(book, conversation_id)
        self._vision_enabled = bool(getattr(params, "vision", False))
        accumulated = ""
        reasoning_acc = ""
        text_persisted = True
        usage_input = 0
        usage_output = 0
        usage_reported = False
        interrupted = False
        try:
            for _iteration in range(self.MAX_TOOL_ITERATIONS):
                yield ("assistant_start", {})
                request = ChatRequest(
                    endpoint=params.endpoint,
                    system_prompt=self._build_system_prompt(),
                    turns=self._build_llm_turns(conversation),
                    tools=self._tool_specs(),
                    temperature=params.temperature,
                    max_tokens=params.max_tokens,
                    reasoning_style=params.reasoning_style,
                    reasoning=params.reasoning,
                )

                accumulated = ""
                reasoning_acc = ""
                text_persisted = True
                stream_error: Optional[StreamError] = None
                calls_ready: Optional[ToolCallsReady] = None
                stop: Optional[TurnComplete] = None

                client = get_llm_client(params.endpoint.protocol)
                stream = client.stream_chat(request)
                try:
                    async for event in stream:
                        if isinstance(event, TextDelta):
                            accumulated += event.text
                            text_persisted = False
                            yield ("token", {"text": event.text})
                        elif isinstance(event, ReasoningDelta):
                            reasoning_acc += event.text
                            yield ("reasoning", {"text": event.text})
                        elif isinstance(event, ToolCallsReady):
                            calls_ready = event
                        elif isinstance(event, TurnComplete):
                            stop = event
                            if (
                                event.input_tokens is not None
                                or event.output_tokens is not None
                            ):
                                usage_reported = True
                                usage_input += event.input_tokens or 0
                                usage_output += event.output_tokens or 0
                        elif isinstance(event, StreamError):
                            stream_error = event
                finally:
                    # Close provider streams deterministically (httpx
                    # responses must not linger until GC).  The protocol
                    # exposes a plain AsyncIterator; generators carry
                    # aclose().
                    aclose = getattr(stream, "aclose", None)
                    if aclose is not None:
                        await aclose()

                if stream_error is not None:
                    yield ("error", {"message": stream_error.message})
                    self._persist_text(conversation, accumulated, reasoning_acc)
                    text_persisted = True
                    return

                if calls_ready is not None:
                    self._persist_assistant_tool_calls(
                        conversation, calls_ready, reasoning_acc
                    )
                    text_persisted = True
                    paused = False
                    async for event in self._execute_tool_calls(
                        conversation, calls_ready
                    ):
                        if event[0] == "tool_confirm":
                            paused = True
                        yield event
                    if paused:
                        return
                    continue

                if stop is not None and stop.stop_reason == StopReason.TOOL_USE:
                    self._persist_text(conversation, accumulated, reasoning_acc)
                    text_persisted = True
                    yield (
                        "error",
                        {"message": "model requested tools but provided no tool calls"},
                    )
                    return

                self._persist_text(conversation, accumulated, reasoning_acc)
                text_persisted = True
                usage = (
                    {"input_tokens": usage_input, "output_tokens": usage_output}
                    if usage_reported
                    else None
                )
                yield (
                    "turn_done",
                    {
                        "stop_reason": (
                            stop.stop_reason.value if stop else StopReason.OTHER.value
                        ),
                        "usage": usage,
                    },
                )
                return

            # Iteration cap exhausted.
            yield ("error", {"message": "tool iteration limit reached"})
            self._persist_text(
                conversation, "(stopped after tool iteration limit)", reasoning_acc
            )
            text_persisted = True
        except (GeneratorExit, asyncio.CancelledError):
            interrupted = True
            raise
        finally:
            if interrupted and not text_persisted and accumulated:
                try:
                    self._persist_text(conversation, accumulated, reasoning_acc)
                except Exception:  # noqa: BLE001 - best effort on cancel
                    logger.exception("failed to persist partial assistant message")

    # ---------------------------------------------------------------- tools

    async def _execute_tool_calls(
        self,
        conversation: Conversation,
        calls_ready: ToolCallsReady,
        resume_call_id: Optional[str] = None,
        always_allowed: frozenset[tuple[str, str]] = frozenset(),
    ) -> AsyncIterator[tuple[str, dict]]:
        '''Execute the model's tool calls, persisting each result.

        Ends immediately after a ``tool_confirm`` event (a destructive tool
        pausing the turn); the caller must then stop the generator.  The
        call matching ``resume_call_id`` skips its confirmation check — it
        is the one the user just approved.
        '''
        for index, call in enumerate(calls_ready.tool_calls):
            parsed = self._parse_arguments(call.arguments_json)
            yield (
                "tool_start",
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": parsed
                    if isinstance(parsed, dict)
                    else call.arguments_json,
                },
            )

            image_keys: list[str] = []
            event_images: list[tuple[str, str]] = []
            tool = self.registry.get(call.name)
            if tool is None:
                content = f"unknown tool: {call.name}"
                is_error = True
            elif not isinstance(parsed, dict):
                content = "invalid arguments JSON"
                is_error = True
            elif (
                tool.confirmation == CONFIRM_ALWAYS
                and call.call_id != resume_call_id
                and (conversation.id, call.name) not in always_allowed
            ):
                # Destructive tool: pause until the user approves.  The
                # rest of the batch is stored and executed after the
                # decision.
                request_id = uuid.uuid4().hex
                self._pending[request_id] = PendingConfirmation(
                    request_id=request_id,
                    conversation_id=conversation.id,
                    call_id=call.call_id,
                    tool_name=call.name,
                    arguments_json=call.arguments_json,
                    remaining_calls=[
                        {
                            "call_id": remaining.call_id,
                            "name": remaining.name,
                            "arguments_json": remaining.arguments_json,
                        }
                        for remaining in calls_ready.tool_calls[index + 1 :]
                    ],
                    created_at=self.now(),
                )
                yield (
                    "tool_confirm",
                    {
                        "request_id": request_id,
                        "call_id": call.call_id,
                        "name": call.name,
                        "arguments": parsed,
                    },
                )
                return
            else:
                try:
                    content, images = self._run_executor(tool, parsed)
                except ToolError as exc:
                    content, images, is_error = str(exc), [], True
                except Exception:  # noqa: BLE001 - reported to the model
                    logger.exception("tool %s failed unexpectedly", call.name)
                    content, images, is_error = (
                        f"internal error while running tool {call.name}",
                        [],
                        True,
                    )
                else:
                    is_error = False
                # Event copies for the chat panel regardless of vision:
                # the user sees the screenshot even when the model cannot.
                event_images = [(image.mime_type, image.data_b64) for image in images]
                if images and self._vision_enabled:
                    self._turn_images[(conversation.id, call.call_id)] = {
                        f"img{i}": (image.mime_type, image.data_b64)
                        for i, image in enumerate(images)
                    }
                    image_keys = sorted(
                        self._turn_images[(conversation.id, call.call_id)]
                    )
                elif images:
                    content += (
                        "\n(screenshot captured, but the active model has no "
                        "vision capability; enable a vision model in "
                        "Preferences > AI to receive images)"
                    )

            content = self._truncate(content)
            conversation.add_message(
                "tool",
                [
                    self._tool_result_part(
                        call.call_id,
                        call.name,
                        content,
                        is_error=is_error,
                        image_keys=image_keys,
                    )
                ],
            )
            yield (
                "tool_result",
                {
                    "call_id": call.call_id,
                    "name": call.name,
                    "content": content,
                    "is_error": is_error,
                    "images": event_images,
                },
            )
        return

    @staticmethod
    def _run_executor(tool: ToolDef, arguments: dict) -> tuple[str, list]:
        '''Invoke a tool executor, normalizing its return value.'''
        result = tool.executor(arguments, ToolContext(host=None))
        if isinstance(result, tuple) and len(result) == 2:
            content, images = result
            return str(content), list(images)
        return str(result), []

    @staticmethod
    def _tool_result_part(
        call_id: str,
        name: str,
        content: str,
        is_error: bool = False,
        image_keys: Optional[list[str]] = None,
    ) -> dict:
        '''Build a persisted tool_result part dict.'''
        return {
            "type": "tool_result",
            "call_id": call_id,
            "name": name,
            "content": content,
            "images": list(image_keys or []),
            "is_error": is_error,
        }

    def _truncate(self, content: str) -> str:
        '''Cap tool-result content before persisting.'''
        if len(content) > self.TOOL_RESULT_LIMIT:
            return content[: self.TOOL_RESULT_LIMIT] + "…truncated"
        return content

    @staticmethod
    def _parse_arguments(raw: object) -> object:
        '''Parse a tool-call arguments JSON string; return the raw value on
        failure.'''
        if isinstance(raw, str):
            try:
                return json.loads(raw)
            except (TypeError, ValueError):
                return raw
        return raw

    def _persist_assistant_tool_calls(
        self,
        conversation: Conversation,
        calls_ready: ToolCallsReady,
        reasoning_text: str = "",
    ) -> None:
        '''Store the assistant message carrying text and tool calls.

        Reasoning parts are display-only and skipped by ``_turns_from_messages``.
        '''
        parts: list[dict] = []
        if reasoning_text.strip():
            parts.append({"type": "reasoning", "text": reasoning_text})
        if calls_ready.text:
            parts.append({"type": "text", "text": calls_ready.text})
        for call in calls_ready.tool_calls:
            parsed = self._parse_arguments(call.arguments_json)
            parts.append(
                {
                    "type": "tool_call",
                    "call_id": call.call_id,
                    "name": call.name,
                    "arguments": (
                        parsed if isinstance(parsed, dict) else call.arguments_json
                    ),
                }
            )
        conversation.add_message("assistant", parts)

    @staticmethod
    def _persist_text(
        conversation: Conversation, text: str, reasoning_text: str = ""
    ) -> None:
        '''Store an assistant text message (no-op when both are blank).'''
        parts: list[dict] = []
        if reasoning_text.strip():
            parts.append({"type": "reasoning", "text": reasoning_text})
        if text:
            parts.append({"type": "text", "text": text})
        if parts:
            conversation.add_message("assistant", parts)

    # ------------------------------------------------------ history replay

    def _build_llm_turns(self, conversation: Conversation) -> list[Turn]:
        '''Convert the active branch of the tree into LLM turns.'''
        return self._turns_from_messages(
            conversation.active_messages(),
            conversation.id,
            self._turn_images,
        )

    @staticmethod
    def _turns_from_messages(
        messages: list,
        conversation_id: str,
        turn_images: dict[tuple[str, str], dict[str, tuple[str, str]]],
    ) -> list[Turn]:
        '''Map stored parts to protocol-agnostic turns.

        Unanswered tool_calls become synthetic error results (a crashed
        session must never leave a dangling call); screenshot bytes are
        re-hydrated from ``turn_images``, expired ones degrade to a note.
        '''
        answered_calls: set[str] = set()
        for message in messages:
            if message.role != "tool":
                continue
            for part in message.parts:
                if part.get("type") == "tool_result":
                    answered_calls.add(part.get("call_id"))

        turns: list[Turn] = []
        for message in messages:
            if message.role == "user":
                parts = []
                for part in message.parts:
                    if part.get("type") == "text":
                        parts.append(TextPart(part.get("text", "")))
                if parts:
                    turns.append(Turn("user", parts))

            elif message.role == "assistant":
                kept: list = []
                synthetic: list[ToolResult] = []
                for part in message.parts:
                    if part.get("type") == "text" and part.get("text"):
                        kept.append(TextPart(part["text"]))
                    elif part.get("type") == "tool_call":
                        raw = part.get("arguments")
                        if not isinstance(raw, str):
                            raw = json.dumps(raw or {}, ensure_ascii=False)
                        call = ToolCall(
                            call_id=part.get("call_id"),
                            name=part.get("name"),
                            arguments_json=raw,
                        )
                        if call.call_id not in answered_calls:
                            synthetic.append(
                                ToolResult(
                                    call_id=call.call_id,
                                    name=call.name,
                                    content="(request expired — no response)",
                                    is_error=True,
                                )
                            )
                            continue
                        kept.append(call)
                if kept:
                    turns.append(Turn("assistant", kept))
                if synthetic:
                    turns.append(Turn("tool", synthetic))

            elif message.role == "tool":
                tool_parts: list = []
                for part in message.parts:
                    if part.get("type") != "tool_result":
                        continue
                    image_keys = part.get("images") or []
                    buffer = turn_images.get((conversation_id, part.get("call_id")), {})
                    image_parts = []
                    for key in image_keys:
                        entry = buffer.get(key)
                        if entry is not None:
                            image_parts.append(
                                ImagePart(mime_type=entry[0], data_b64=entry[1])
                            )
                    if image_keys:
                        hydrated = {key for key in image_keys if buffer.get(key)}
                        missing = [k for k in image_keys if k not in hydrated]
                        if missing:
                            tool_parts.append(
                                TextPart(
                                    f"(screenshots {', '.join(missing)} were shown "
                                    "earlier, no longer available)"
                                )
                            )
                    tool_parts.append(
                        ToolResult(
                            call_id=part.get("call_id"),
                            name=part.get("name"),
                            content=part.get("content", ""),
                            images=image_parts,
                            is_error=bool(part.get("is_error")),
                        )
                    )
                if tool_parts:
                    turns.append(Turn("tool", tool_parts))

        return turns

    # ------------------------------------------------------- pending state

    def _require_conversation(
        self, book: ChatBook, conversation_id: str
    ) -> Conversation:
        '''Fetch a conversation or raise.'''
        conversation = book.conversation(conversation_id)
        if conversation is None:
            raise ConversationNotFoundError(f"conversation {conversation_id} not found")
        return conversation

    def _always_allowed_for(self, conversation_id: str) -> frozenset[tuple[str, str]]:
        '''Return the (conversation, tool) pairs exempt from confirmation.

        Currently none persist across turns in BrickGen: "always allow"
        applies per resume decision via the argument, not session state.
        '''
        return frozenset()

    def pending_confirmation(
        self, conversation_id: str
    ) -> Optional[PendingConfirmation]:
        '''Return the conversation's paused confirmation, if any.'''
        self._purge_expired_confirmations()
        for confirmation in self._pending.values():
            if confirmation.conversation_id == conversation_id:
                return confirmation
        return None

    def _purge_expired_confirmations(self) -> None:
        '''Drop confirmations older than the TTL.'''
        cutoff = self.now() - self.CONFIRMATION_TTL_S
        stale = [
            request_id
            for request_id, confirmation in self._pending.items()
            if confirmation.created_at < cutoff
        ]
        for request_id in stale:
            del self._pending[request_id]

    def _drop_pending_for(self, conversation_id: str) -> None:
        '''Forget a conversation's paused confirmation (superseded turn).'''
        stale = [
            request_id
            for request_id, confirmation in self._pending.items()
            if confirmation.conversation_id == conversation_id
        ]
        for request_id in stale:
            del self._pending[request_id]

    def _clear_turn_images(self, conversation_id: str) -> None:
        '''Drop hydrated screenshot bytes of past turns.'''
        stale = [key for key in self._turn_images if key[0] == conversation_id]
        for key in stale:
            del self._turn_images[key]
