'''
File:   tools.py
Brief:  BrickGen agent tools: scene inspection, block/assembly editing,
        print placement, screenshots, camera and file operations.
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.0.0

Every executor calls a ToolHost (the GUI bridge in the app, a stub in
tests) and formats its result as a JSON string for the model.  Destructive
tools declare ``confirmation="always"``: the service pauses the turn until
the user approves (undo is always available in the app anyway).
'''

from __future__ import annotations

import base64
import json
from typing import Any, Callable

from brickgen.services.ai.agent.base import CONFIRM_ALWAYS, ToolDef, ToolError
from brickgen.services.ai.llm.types import ImagePart

# Block fields the agent may pass verbatim to add/update block tools.
BLOCK_FIELDS = (
    "cells_x",
    "cells_y",
    "pins_enabled",
    "tubes_enabled",
    "excluded_cells",
    "flat_cells",
    "stud_cells",
    "sloped_cells",
    "chamfered_cells",
    "round_cells",
)
INSTANCE_FIELDS = ("position_x", "position_y", "color", "quantity")

_SHARED_SCHEMA_PROPS = {
    "unit_size": {"type": "number", "description": "Cell pitch, mm (one stud unit)."},
    "wall_thickness": {"type": "number", "description": "Shell wall thickness, mm."},
    "block_height": {"type": "number", "description": "Block body height, mm."},
    "clearance_xy": {
        "type": "number",
        "description": "XY stud clearance, mm (negative = stud oversize).",
    },
    "clearance_z": {"type": "number", "description": "Z tube/cavity clearance, mm."},
}

_CELL_LIST_ITEMS = {
    "excluded_cells": "removed cell",
    "flat_cells": "flat-top cell",
    "stud_cells": "studded cell",
    "round_cells": "stadium-rounded cell",
}


def _cell_array_schema(label: str) -> dict:
    '''JSON schema for one [ix, iy] cell-pair list.'''
    return {
        "type": "array",
        "description": f"List of [ix, iy] pairs (0-based), each a {label}.",
        "items": {
            "type": "array",
            "items": {"type": "integer"},
            "minItems": 2,
            "maxItems": 2,
        },
    }


def _block_properties(with_index: bool) -> dict:
    '''Shared properties of add_block / update_block schemas.'''
    props: dict[str, Any] = {}
    if with_index:
        props["index"] = {
            "type": "integer",
            "description": "0-based block index from get_blocks.",
        }
    props.update(
        {
            "cells_x": {"type": "integer", "minimum": 1, "maximum": 64},
            "cells_y": {"type": "integer", "minimum": 1, "maximum": 64},
            "pins_enabled": {"type": "boolean"},
            "tubes_enabled": {"type": "boolean"},
        }
    )
    for field, label in _CELL_LIST_ITEMS.items():
        props[field] = _cell_array_schema(label)
    props["sloped_cells"] = {
        "type": "array",
        "description": (
            "List of [ix, iy, side, rise]: side in \"+X\",\"-X\",\"+Y\",\"-Y\" "
            "(string), rise 1..16 in unit steps."
        ),
        "items": {
            "type": "array",
            "description": "[ix, iy, side, rise]",
            "items": {},
            "minItems": 4,
            "maxItems": 4,
        },
    }
    props["chamfered_cells"] = {
        "type": "array",
        "description": (
            "List of [ix, iy, side] bottom-rim chamfers; side in "
            "\"+X\",\"-X\",\"+Y\",\"-Y\" (must face outward)."
        ),
        "items": {"type": "array", "items": {}, "minItems": 3, "maxItems": 3},
    }
    props.update(
        {
            "position_x": {"type": "number", "description": "Block center X, mm."},
            "position_y": {"type": "number", "description": "Block center Y, mm."},
            "color": {"type": "string", "description": "\"#rrggbb\" hex color."},
            "quantity": {"type": "integer", "minimum": 0, "maximum": 100000},
        }
    )
    return props


def _host_call(host: Any, method: str, **kwargs: Any) -> dict:
    '''Invoke a host method; a {"error": ...} reply raises ToolError.'''
    result = getattr(host, method)(**kwargs)
    if isinstance(result, dict) and result.get("error"):
        raise ToolError(str(result["error"]))
    return result or {}


def _dump(value: Any) -> str:
    '''Serialize a tool result dict for the model.'''
    return json.dumps(value, ensure_ascii=False, indent=1)


def build_registry(host: Any) -> dict[str, ToolDef]:
    '''Build the BrickGen tool registry bound to a ToolHost.

    Args:
        host: Object exposing the scene methods (the GUI bridge; plain
            stubs in tests).  Each executor calls exactly one host method.

    Returns:
        Mapping tool name -> ToolDef.
    '''

    def tool(
        name: str,
        description: str,
        properties: dict,
        executor: Callable[[dict], str | tuple],
        *,
        confirmation: str = "none",
        prompt_hint: str = "",
        required: list[str] | None = None,
    ) -> tuple[str, ToolDef]:
        schema: dict[str, Any] = {"type": "object", "properties": properties}
        if required:
            schema["required"] = required
        schema["additionalProperties"] = False

        def run(args: dict, _ctx: Any, executor=executor) -> Any:
            return executor(args)

        return name, ToolDef(
            name=name,
            description=description,
            parameters_json_schema=schema,
            executor=run,
            confirmation=confirmation,
            prompt_hint=prompt_hint,
        )

    registry: dict[str, ToolDef] = {}

    # ---------------------------------------------------------- inspection
    registry.update(
        [
            tool(
                "get_blocks",
                "List every block of the current scene with its geometry, "
                "per-cell features, position, color and quantity.",
                {},
                lambda args: _dump(_host_call(host, "get_blocks")),
                prompt_hint="Call this before any block edit.",
            ),
            tool(
                "get_assembly",
                "List the assembled pieces (Assemble tab) with ids, block "
                "assignment, poses and placement counts.",
                {},
                lambda args: _dump(_host_call(host, "get_assembly")),
            ),
            tool(
                "get_print_layout",
                "Show print bed settings and the per-bed piece layout of "
                "the print placement tab.",
                {},
                lambda args: _dump(_host_call(host, "get_print_layout")),
            ),
        ]
    )

    # ------------------------------------------------------ block editing
    registry.update(
        [
            tool(
                "add_block",
                "Add a new block to the scene. Geometry is validated "
                "(grid limits, cell conflicts); position defaults to a "
                "free spot right of the current scene.",
                _block_properties(with_index=False),
                lambda args: _dump(_host_call(host, "add_block", values=args)),
            ),
            tool(
                "update_block",
                "Update one existing block: any geometry, position, color "
                "or quantity field. Omitted fields stay unchanged.",
                _block_properties(with_index=True),
                lambda args: _dump(_host_call(host, "update_block", values=args)),
                required=["index"],
            ),
            tool(
                "remove_blocks",
                "Remove blocks from the scene by index. Destructive.",
                {
                    "indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "minItems": 1,
                    }
                },
                lambda args: _dump(
                    _host_call(host, "remove_blocks", indices=args.get("indices", []))
                ),
                confirmation=CONFIRM_ALWAYS,
                required=["indices"],
            ),
            tool(
                "set_shared_settings",
                "Change shared geometry every block inherits (unit size, "
                "wall, height, clearances).",
                _SHARED_SCHEMA_PROPS,
                lambda args: _dump(
                    _host_call(host, "set_shared_settings", values=args)
                ),
            ),
        ]
    )

    # ------------------------------------------------------------ assembly
    registry.update(
        [
            tool(
                "place_pieces",
                "Place one or more copies of a block on the assembly floor "
                "(or stacked at position_z). Positions are checked for "
                "collisions; multiple pieces go into a row along +X.",
                {
                    "block_index": {
                        "type": "integer",
                        "description": "0-based block index from get_blocks.",
                    },
                    "count": {"type": "integer", "minimum": 1, "maximum": 1000},
                    "position_x": {"type": "number"},
                    "position_y": {"type": "number"},
                    "position_z": {
                        "type": "number",
                        "description": "Bottom height, mm (0 = floor).",
                    },
                    "rot_z": {
                        "type": "integer",
                        "description": "Quarter turns 0..3 (90° counter-clockwise).",
                        "minimum": 0,
                        "maximum": 3,
                    },
                    "flipped": {"type": "boolean"},
                },
                lambda args: _dump(_host_call(host, "place_pieces", values=args)),
                required=["block_index"],
            ),
            tool(
                "move_piece",
                "Move/rotate/flip one assembled piece by uid. Refused when "
                "the new pose intersects another piece.",
                {
                    "uid": {"type": "string"},
                    "position_x": {"type": "number"},
                    "position_y": {"type": "number"},
                    "position_z": {"type": "number"},
                    "rot_z": {"type": "integer", "minimum": 0, "maximum": 3},
                    "flipped": {"type": "boolean"},
                },
                lambda args: _dump(_host_call(host, "move_piece", values=args)),
                required=["uid"],
            ),
            tool(
                "remove_pieces",
                "Remove assembled pieces by uid. Destructive.",
                {
                    "uids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "minItems": 1,
                    }
                },
                lambda args: _dump(
                    _host_call(host, "remove_pieces", uids=args.get("uids", []))
                ),
                confirmation=CONFIRM_ALWAYS,
                required=["uids"],
            ),
            tool(
                "clear_assembly",
                "Remove ALL assembled pieces (blocks stay). Destructive.",
                {},
                lambda args: _dump(_host_call(host, "clear_assembly")),
                confirmation=CONFIRM_ALWAYS,
            ),
        ]
    )

    # ------------------------------------------------------------ printing
    registry.update(
        [
            tool(
                "auto_place",
                "Repack pieces onto the selected print beds (MaxRects). "
                "Omit beds for all of them.",
                {
                    "beds": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "0-based bed indices to repack.",
                    },
                    "by_color": {"type": "boolean"},
                    "even": {"type": "boolean"},
                },
                lambda args: _dump(
                    _host_call(
                        host,
                        "auto_place",
                        beds=args.get("beds"),
                        by_color=args.get("by_color", True),
                        even=args.get("even", True),
                    )
                ),
            ),
            tool(
                "set_beds",
                "Change print bed size/count/gap. Pieces that no longer "
                "fit move to staging.",
                {
                    "width": {"type": "number", "minimum": 10, "maximum": 2000},
                    "depth": {"type": "number", "minimum": 10, "maximum": 2000},
                    "count": {"type": "integer", "minimum": 1, "maximum": 64},
                    "gap": {"type": "number", "minimum": 0, "maximum": 100},
                },
                lambda args: _dump(_host_call(host, "set_beds", values=args)),
            ),
        ]
    )

    # -------------------------------------------------------- scene / view
    registry.update(
        [
            tool(
                "screenshot",
                "Capture the 3D view as an image so you can see the scene. "
                "Returns an image only when the active model supports "
                "vision; otherwise the capture is described in text.",
                {
                    "tab": {
                        "type": "string",
                        "enum": ["current", "planning", "assemble", "placement"],
                        "description": "Which tab to capture (default: current).",
                    }
                },
                lambda args: _screenshot_exec(host, args.get("tab", "current")),
                prompt_hint=("Use after scene changes to verify the result visually."),
            ),
            tool(
                "set_camera",
                "Move the active viewport camera to a standard view.",
                {
                    "preset": {
                        "type": "string",
                        "enum": [
                            "top",
                            "bottom",
                            "front",
                            "back",
                            "left",
                            "right",
                            "iso",
                            "fit",
                        ],
                    }
                },
                lambda args: _dump(
                    _host_call(host, "set_camera", preset=args.get("preset", "fit"))
                ),
                required=["preset"],
            ),
            tool(
                "show_tab",
                "Switch the main window between Planning / Assemble / "
                "Print placement tabs (0, 1, 2).",
                {"index": {"type": "integer", "minimum": 0, "maximum": 2}},
                lambda args: _dump(
                    _host_call(host, "show_tab", index=args.get("index", 0))
                ),
                required=["index"],
            ),
        ]
    )

    # ------------------------------------------------------------- files
    registry.update(
        [
            tool(
                "export_print",
                "Export the print layout: one file per bed (or one world "
                "file). Returns the written file paths.",
                {
                    "directory": {
                        "type": "string",
                        "description": "Output folder (default: project folder).",
                    },
                    "format": {
                        "type": "string",
                        "enum": ["STEP", "STL", "AMF", "3MF", "SVG", "VRML", "BREP"],
                    },
                    "per_bed": {"type": "boolean"},
                },
                lambda args: _dump(
                    _host_call(
                        host,
                        "export_print",
                        directory=args.get("directory"),
                        file_format=args.get("format"),
                        per_bed=args.get("per_bed"),
                    )
                ),
            ),
            tool(
                "save_project",
                "Save the current project. Without a path it saves to the "
                "existing project file; with one it acts like Save As.",
                {"path": {"type": "string"}},
                lambda args: _dump(
                    _host_call(host, "save_project", path=args.get("path"))
                ),
            ),
        ]
    )

    return registry


def _screenshot_exec(host: Any, tab: str) -> tuple:
    '''Screenshot executor: returns content plus an ImagePart.'''
    result = _host_call(host, "screenshot", tab=tab)
    png_b64 = result.get("png")
    if not png_b64:
        return _dump(result), []
    content = json.dumps(
        {k: v for k, v in result.items() if k != "png"}, ensure_ascii=False
    )
    image = ImagePart(mime_type=result.get("mime", "image/png"), data_b64=png_b64)
    return content, [image]


def decode_png(png_b64: str) -> bytes:
    '''Decode a base64 screenshot payload (helper for tests/UI).'''
    return base64.b64decode(png_b64)
