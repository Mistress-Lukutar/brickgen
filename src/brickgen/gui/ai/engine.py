'''
File:   engine.py
Brief:  ChatEngine: agent turns on a background asyncio thread -> Qt signals.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.0.0

One daemon thread hosts a persistent asyncio event loop; agent turns are
submitted with ``run_coroutine_threadsafe``.  Every loop event tuple is
forwarded as the :data:`event_received` Qt signal (queued connection hops
it to the GUI thread automatically).  The service instance lives on the
engine; its ``get_llm_client`` seam is patchable for tests.
'''

from __future__ import annotations

import asyncio
import concurrent.futures
import logging
import threading
from typing import Any, Optional

from PySide6.QtCore import QObject, Signal

from brickgen.services.ai.agent.service import (
    AgentService,
    BusyError,
    ChatServiceError,
    TurnParams,
)
from brickgen.services.ai.chat_models import ChatBook

logger = logging.getLogger(__name__)


class ChatEngine(QObject):
    '''Runs agent turns off the GUI thread and streams events as signals.'''

    #: (event_name, payload) tuples from the agent loop.
    event_received = Signal(str, object)
    #: Emitted once per finished turn: "done" | "stopped" | "error".
    turn_finished = Signal(str)
    #: Busy flag flipped at turn start/end.
    busy_changed = Signal(bool)

    def __init__(self, service: AgentService, parent: QObject | None = None) -> None:
        '''Create the engine.

        Args:
            service: The agent service (registry + chat store seam).
            parent: Optional Qt parent.
        '''
        super().__init__(parent)
        self._service = service
        self._loop: asyncio.AbstractEventLoop | None = None
        self._started = threading.Event()
        self._task: Optional[concurrent.futures.Future] = None
        self._busy = False
        self._thread = threading.Thread(
            target=self._run_loop, name="brickgen-agent", daemon=True
        )

    # ------------------------------------------------------------ lifecycle

    def start(self) -> None:
        '''Start the worker thread and wait for its event loop.'''
        if self._thread.is_alive():
            return
        self._thread.start()
        self._started.wait(timeout=10.0)

    def _run_loop(self) -> None:
        '''Thread body: own event loop, alive until the process exits.'''
        self._loop = asyncio.new_event_loop()
        asyncio.set_event_loop(self._loop)
        self._started.set()
        self._loop.run_forever()

    def shutdown(self) -> None:
        '''Stop a running turn and terminate the loop (best effort).'''
        self.stop()
        if self._loop is not None and self._loop.is_running():
            self._loop.call_soon_threadsafe(self._loop.stop)

    @property
    def busy(self) -> bool:
        '''True while a turn is in flight.'''
        return self._busy

    @property
    def service(self) -> AgentService:
        '''The agent service instance.'''
        return self._service

    # ---------------------------------------------------------------- turns

    def run_turn(
        self,
        book: ChatBook,
        conversation_id: str,
        text: str,
        params: TurnParams,
        edit_of_message_id: Optional[str] = None,
    ) -> None:
        '''Start one user-message turn (or an edit/retry branch).

        Raises:
            RuntimeError: The engine loop is not running.
            BusyError: A turn is already running (raised synchronously).
                ChatServiceError for unknown conversation / bad edit target
                is NOT raised to the caller — it surfaces as an ("error",
                {"message": ...}) event plus turn_finished("error").
        '''
        if self._busy:
            raise BusyError("another turn is already running")
        coro = self._turn_coroutine(
            self._service.run_message_turn(
                book,
                conversation_id,
                text,
                params,
                edit_of_message_id=edit_of_message_id,
            )
        )
        self._submit(coro)

    def resume_confirm(
        self,
        book: ChatBook,
        conversation_id: str,
        request_id: str,
        params: TurnParams,
        approved: bool,
        always_allow: bool = False,
    ) -> None:
        '''Resolve a pending tool confirmation and continue the turn.'''
        if self._busy:
            raise BusyError("another turn is already running")
        coro = self._turn_coroutine(
            self._service.resume_tool_decision(
                book,
                conversation_id,
                request_id,
                params,
                approved,
                always_allow=always_allow,
            )
        )
        self._submit(coro)

    def _turn_coroutine(self, iterator: Any) -> Any:
        '''Wrap an async generator: emit events, then finish bookkeeping.'''

        async def _run() -> None:
            self._busy = True
            self.busy_changed.emit(True)
            status = "done"
            try:
                async for name, payload in iterator:
                    self.event_received.emit(str(name), payload)
            except asyncio.CancelledError:
                status = "stopped"
                raise
            except ChatServiceError as exc:
                status = "error"
                self.event_received.emit("error", {"message": str(exc)})
            except Exception:  # noqa: BLE001 - surfaced in the chat
                logger.exception("agent turn crashed")
                status = "error"
                self.event_received.emit(
                    "error", {"message": "internal agent error (see the log)"}
                )
            finally:
                aclose = getattr(iterator, "aclose", None)
                if aclose is not None:
                    try:
                        await aclose()
                    except Exception:  # noqa: BLE001 - best effort
                        pass
                self._busy = False
                self.busy_changed.emit(False)
                self.turn_finished.emit(status)

        return _run()

    def _submit(self, coro: Any) -> None:
        '''Schedule a turn coroutine on the worker loop.'''
        if self._loop is None or not self._loop.is_running():
            raise RuntimeError("agent engine loop is not running")
        self._task = asyncio.run_coroutine_threadsafe(coro, self._loop)

    def stop(self) -> None:
        '''Cancel the running turn, if any (async-safe from any thread).'''
        task = self._task
        loop = self._loop
        if task is None or loop is None or not loop.is_running():
            return
        if task.done():
            return

        def _cancel() -> None:
            if not task.done():
                task.cancel()

        try:
            loop.call_soon_threadsafe(_cancel)
        except RuntimeError:  # loop just closed
            pass

    def wait_idle(self, timeout: float = 300.0) -> bool:
        '''Block until no turn is running (test convenience).'''
        import time

        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self._busy:
                return True
            time.sleep(0.02)
        return False

    def result_of(self, future: concurrent.futures.Future) -> Any:
        '''Blocking result helper reserved for future one-shot calls.'''
        return future.result(timeout=120.0)
