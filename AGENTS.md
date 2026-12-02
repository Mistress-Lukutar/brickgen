# BrickGen — Agent Instructions

Parametric stud-block (LEGO-like) generator built on CadQuery/OCC, with a PySide6 + PyVista GUI, Typer CLI, and multi-format export (STEP/STL/AMF/3MF/SVG/VRML/BREP). Windows-first; requires Python ≥3.11. No README/docs — this file is the primary guide.

## Layout

- `src/brickgen/core/` — geometry domain: `models.py` (Pydantic `BlockSettings`, validators, `MAX_CELLS=64` sanity limits), `project.py` (project/scene models + print-placement + per-project view models), `builder.py` (CadQuery geometry), `exceptions.py`. No Qt imports allowed here.
- `src/brickgen/services/` — export, placement engine (`placement_service.py`, pure), print-bed compounds (`print_export.py`, cadquery allowed), template library, settings/project I/O (`project_io.py` — the `.bgp` container), project preview rendering (`preview_render.py`, pyvista off-screen), Windows file association (`fileassoc.py`, winreg HKCU). No Qt.
- `src/brickgen/gui/` — PySide6 + PyVistaQt UI (`app.py`, `preview.py`, planning tab; `placement_view.py`/`placement_panel.py`, print-placement tab; `start_dialog.py` shows embedded thumbnails), background jobs (`jobs.py` process queue, `jobtasks.py` worker-side tasks).
- `src/brickgen/cli/` — Typer headless entry (`brickgen` script; commands `export` — project file → per-bed files, `formats`); GUI entry is `brickgen-gui` / `python -m brickgen.gui.app`.
- `src/brickgen/services/ai/` — LLM client layer ported from synth-gallery (`llm/`: types/sse/factory/openai/anthropic/gemini/reasoning, httpx async), AI settings models (`settings_models.py`, `AiSettings` in AppSettings), chat store (`chat_models.py`, ChatBook/Conversation tree), agent loop (`agent/service.py`) + tool specs/executors (`agent/tools.py`). No Qt.
- `src/brickgen/gui/ai/` — chat UI: `engine.py` (daemon-thread asyncio loop → Qt signals), `bridge.py` (ToolHost on the GUI thread), `chat_panel.py` (sidebar chat panel), `preferences_ai.py` (AI preferences page).
- `src/brickgen/data/` — built-in block templates (`templates/*.json`) + app icon (`icon.ico`), packaged as package data.
- `tests/unit/` — pytest; AI tests in `ai/` (LLM clients, agent loop, chat models); `tools/bump-version.py` — version/date bump across files; `scripts/setup.ps1` + `start.bat` — venv bootstrap and GUI launcher.

## Commands

`uv` and `ruff` are NOT on PATH; system Python lacks the deps. Always use the venv (Git Bash paths):

```bash
.venv/Scripts/python.exe -m pytest -q                    # all tests
.venv/Scripts/python.exe -m pytest tests/unit/test_builder.py -q   # focused
.venv/Scripts/python.exe -m ruff check src tests
.venv/Scripts/python.exe -m ruff format --config "format.quote-style='preserve'" src tests
.venv/Scripts/python.exe -m mypy src
.venv/Scripts/python.exe tools/bump-version.py patch     # bumps pyproject, __init__.py, file headers
```

## Conventions

- Every file starts with a `'''` header docstring: File / Brief / Author (Mistress-Lukutar) / Date / Version. Follow it on new files.
- The whole repo uses `'''` (single-quote) docstrings. **Never run plain `ruff format`** — the default rewrites all quotes to `"""`; use the `--config "format.quote-style='preserve'"` invocation above.
- Ruff: line-length 88, rules E/F/W/I. mypy: python 3.11, `mypy_path=src`; `py.typed` is shipped.

## Architecture / gotchas

- **OCC topology:** any grouped multi-tool boolean in `builder.py` must keep the `Shape.clean()` (UnifySameDomain) pass via `_as_single_solid` — one-shot `fuse(*tools)` leaves unmerged coplanar faces that SEGFAULT the OCC mesher on ≥24×24 blocks.
- **Threading:** OCC booleans release the GIL, but Python-side loops don't; threads freeze the UI. All heavy GUI work must go through `gui/jobs.py` JobQueue (single-worker spawn `ProcessPoolExecutor`). `cq.Workplane`/OCC shapes cannot pickle: models stay cached in the worker (LRU in `jobtasks.py`); meshes cross the process boundary only as numpy arrays (`preview.mesh_to_arrays` / `mesh_from_arrays`).
- **Preview "edges"** = mesh wireframe derived from the triangle mesh only. Never reintroduce B-Rep edge sampling or wireframe-from-topology.
- `BRepMesh_IncrementalMesh` silently skips already-meshed shapes — mesh benchmarks must run in fresh processes or numbers are fake.
- Settings/templates are Pydantic-validated (`validate_settings`).
- **Project format (.bgp, since 1.0):** projects are ZIP containers — `mimetype` (STORED, first entry), `project.json` (DEFLATED, compact `separators=(",",":")`, schema `{"name":"brickgen-project","version":1}`), optional `thumbnail.png` (STORED, rendered off-screen by `preview_render.render_scene_png` from `PreviewWidget.scene_snapshot()` on every GUI save — a render failure must NEVER block saving). Optional `chats.json` entry (schema `{"name":"brickgen-chats","version":1}`) holds the project-bound AI chat history; old builds silently ignore it and it is NOT part of the pydantic `Project` (never enters undo snapshots) — `ChatBook` lives on MainWindow, serialized in `_write_project` / loaded in `_load_project_path` via `load_chats`. `save_project`/`load_project` in `project_io.py` are the only I/O (save returns None; atomic via `.tmp` + `os.replace`); `read_thumbnail` serves the start screen. **No migrations exist**: legacy plain-JSON 0.x files (schema v4–v12, legacy presets, legacy template format, legacy BlockSettings keys) are rejected with explicit errors — do NOT reintroduce migration code in the app; the one-off converter lives OUTSIDE the repo (`.agents/`, untracked). A container whose schema version ≠ 1 raises.
- **File association:** per-user HKCU registration via `services/fileassoc.py` (Preferences dialog button; `associate()`/`disassociate()`/`is_associated()`, ProgID `BrickGen.Project.1` → `pythonw -m brickgen.gui.app "%1"`). Explorer THUMBNAILS for .bgp would need a native `IThumbnailProvider` COM DLL — NOT implemented (optional future work); pure-Python/pywin32 handlers don't work (Explorer loads only in-proc DLLs).
- **Placement engine:** the print-placement tab renders *pieces* (one per block × quantity) from meshes cached per block (`_block_meshes`); `sync_pieces` runs after every applied generation and on tab enter — new blocks are MaxRects-packed into bed 0's free space (existing pieces never move; staging as fallback), removed blocks drop their pieces. A gap-only bed-settings change never touches piece positions (only width/depth/count changes migrate out-of-bounds pieces to staging via `stage_pieces`). Piece positions are ZONE-LOCAL (bed origin at bottom-left; staging zone left of bed 0, zones separated by `BED_GAP_MM=20`). Flip 180° = rotate about X + lift by `total_height`; 90° rotation (`PrintPiece.rotated90`) is set ONLY by the packing (`_maxrects_pack` tries unrotated first) — footprint swaps via `piece_dims` everywhere (collision, bounds, SSAO meta). Mesh variants cached by `(block, flipped, rotated90)` (rotZ 90 then flip+lift); export mirrors the same transform order. Export writes one file per bed (`<stem>_bedNN.ext`), only pieces fully inside the bed.
- **GUI tests:** always reuse a module-scoped `MainWindow` fixture and clear `_dirty` before `close()` — `closeEvent` opens a modal "unsaved changes" prompt that hangs forever under `QT_QPA_PLATFORM=offscreen`; leaked per-test windows exhaust memory (OpenBLAS allocation failures). Kill leftover >100MB python worker processes and rerun when pytest stalls silently.

## AI agent

- **Agent loop** (`services/ai/agent/service.py`): streamed turn loop ≤255 iterations emitting tuple events `("assistant_start"|"token"|"reasoning"|"tool_start"|"tool_result"|"tool_confirm"|"turn_done"|"error", payload)`; destructive tools pause on `tool_confirm` and `resume_confirm(request_id, approved, always)` continues; tool results truncated to 16k chars; history rebuild from the message tree synthesizes error results for dangling tool_calls and replaces screenshot images with "no longer available" on replay. Reasoning deltas accumulate per iteration and persist as a display-only ``{"type":"reasoning"}`` part (skipped by replay); the chat panel renders one unified `TurnCard` per assistant message — streaming fills it in place and ``stream_end`` never re-renders.
- **Tools** (`agent/tools.py`): 18 tools over a `ToolHost` protocol (plain data in/out, blocking): block CRUD (`add_block`/`update_block`/`remove_blocks`[confirm]/`set_shared_settings`), assembly (`place_pieces` with collision check via `assemble_pose_collides`, `move_piece`, `remove_pieces`[confirm], `clear_assembly`[confirm]), print layout (`auto_place`, `set_beds`), scene (`screenshot`, `set_camera`, `show_tab`), files (`export_print` via job queue, `save_project`), read-only (`get_blocks`/`get_assembly`/`get_print_layout`). Destructive = exactly the [confirm] ones; everything else rolls back via undo.
- **GUI bridge** (`gui/ai/bridge.py`): agent-thread executors call GUI slots via `QMetaObject.invokeMethod(..., BlockingQueuedConnection)`; every mutation goes through the canonical MainWindow funnel (`_begin_edit` → mutate → dirty marks → `_sync_*` → `_on_generate`) so agent edits are undoable and auto-regenerated. `set_suspended(True)` rejects in-flight calls while chats/project are swapped (a stopping turn's last call must not land on the new state). Confirm decisions made while the engine is still busy are deferred (`_deferred_confirm`) and submitted on `turn_finished`.
- **Engine** (`gui/ai/engine.py`): daemon thread owns an asyncio loop; `run_turn`/`stop`/`resume_confirm`/`fetch_models` via `run_coroutine_threadsafe`; events cross to Qt as signals. Never run the loop on the GUI thread.
- **Screenshots**: active tab → live `grabFramebuffer` with the current camera; inactive tab → `scene_snapshot()` + `render_scene_png`; result becomes an image tool_result for vision models, non-vision models get a text hint but the panel still shows the image.
- **API keys** are stored as plaintext in settings.json (user decision — do not "fix").
- **httpx>=0.27** is the only new runtime dependency.

## History note

README.md and docs/ were purged from all git history (2026-11-16); old history exists only in `brickgen-backup-20261116.bundle`. Don't try to browse docs from git log.
