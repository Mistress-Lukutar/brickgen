'''
File:   base.py
Brief:  Tool definition types for the BrickGen agent (JSON-Schema specs).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

# Executor confirmation policy: "none" runs immediately, "always" pauses
# the turn until the user approves (destructive tools).
CONFIRM_NONE = "none"
CONFIRM_ALWAYS = "always"


class ToolError(Exception):
    '''Tool failure reported back to the model as an error result.'''


@dataclass
class ToolContext:
    '''Handed to every tool executor.

    Attributes:
        host: The ToolHost implementation (the GUI bridge in the app; a
            plain stub in tests).  Executors call host methods to reach
            the scene; the host is responsible for thread marshaling.
    '''

    host: Any


# Executors return a plain string result, or a ``(content, images)`` tuple
# where images is a list of ImagePart (screenshots).  Anything else raised
# as ToolError becomes an error tool_result.
Executor = Callable[[dict, ToolContext], Any]


@dataclass
class ToolDef:
    '''One agent tool: JSON-Schema spec plus executor.'''

    name: str
    description: str
    parameters_json_schema: dict
    executor: Executor
    confirmation: str = CONFIRM_NONE
    # Extra guidance appended to the system prompt when the tool is
    # available (synth-style tool-conditional instructions).
    prompt_hint: str = ""


@dataclass
class PendingConfirmation:
    '''A paused destructive tool call awaiting the user's decision.'''

    request_id: str
    conversation_id: str
    call_id: str
    tool_name: str
    arguments_json: str
    remaining_calls: list[dict] = field(default_factory=list)
    created_at: float = 0.0
