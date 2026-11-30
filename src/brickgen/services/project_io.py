'''
File:   project_io.py
Brief:  ZIP-container save/load of BrickGen multi-block projects (v1 schema).
Author: Mistress-Lukutar
Date:   2026-11-30
Version: v1.1.0
'''

from __future__ import annotations

import json
import logging
import os
import zipfile
from pathlib import Path

from brickgen.core.exceptions import ProjectIOError
from brickgen.core.project import (
    SHARED_SETTING_FIELDS,
    Project,
)

logger = logging.getLogger(__name__)

PROJECT_SCHEMA_KEY = "schema"
PROJECT_SCHEMA_NAME = "brickgen-project"
PROJECT_SCHEMA_VERSION = 1
PROJECT_MIMETYPE = "application/x-brickgen-project"
PROJECT_FILE_SUFFIX = ".bgp"
PROJECT_JSON_ENTRY = "project.json"
PROJECT_THUMBNAIL_ENTRY = "thumbnail.png"
PROJECT_CHATS_ENTRY = "chats.json"


def save_project(
    project: Project,
    path: Path,
    thumbnail_png: bytes | None = None,
    chats: dict | None = None,
) -> None:
    '''Serialize a project to a ZIP-container file.

    The container holds ``mimetype`` (stored), ``project.json`` (deflated),
    optionally ``thumbnail.png`` (stored), and optionally ``chats.json``
    (deflated) — the project-bound AI chat history.  Atomic write via a
    temp file + ``os.replace``.

    Args:
        project: The project to persist.
        path: Destination ``*.bgp`` path (parent directories are created).
        thumbnail_png: Optional PNG bytes; when truthy the entry is added.
        chats: Optional chats container payload (see
            ``services.ai.chat_models``). When ``None``, an existing
            ``chats.json`` entry is preserved verbatim.

    Raises:
        ProjectIOError: If the file cannot be written or the ZIP fails.
    '''
    path = path.expanduser().resolve()
    payload = {
        PROJECT_SCHEMA_KEY: {
            "name": PROJECT_SCHEMA_NAME,
            "version": PROJECT_SCHEMA_VERSION,
        },
        "settings": {
            field: getattr(project.settings, field) for field in SHARED_SETTING_FIELDS
        },
        "blocks": [block.model_dump() for block in project.blocks],
        "print_layout": project.print_layout.model_dump(),
        "assemble": project.assemble.model_dump(),
        "view": project.view.model_dump(),
        "export": project.export.model_dump(),
    }
    if chats is None:
        chats = _read_chats_payload(path)

    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("mimetype", PROJECT_MIMETYPE, compress_type=zipfile.ZIP_STORED)
            zf.writestr(
                PROJECT_JSON_ENTRY,
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                compress_type=zipfile.ZIP_DEFLATED,
            )
            if thumbnail_png:
                zf.writestr(
                    PROJECT_THUMBNAIL_ENTRY,
                    thumbnail_png,
                    compress_type=zipfile.ZIP_STORED,
                )
            if chats:
                zf.writestr(
                    PROJECT_CHATS_ENTRY,
                    json.dumps(chats, ensure_ascii=False, separators=(",", ":")),
                    compress_type=zipfile.ZIP_DEFLATED,
                )
        os.replace(tmp, path)
    except BaseException as exc:  # noqa: BLE001 - clean up tmp on any failure
        if tmp.exists():
            tmp.unlink(missing_ok=True)
        raise ProjectIOError(f"Cannot write project to {path}: {exc}") from exc

    logger.info("Project saved to %s", path)


def _read_chats_payload(path: Path) -> dict | None:
    '''Read an existing ``chats.json`` payload from a container (best effort).

    Used by ``save_project`` when the caller passes ``chats=None``: the
    chat history must survive scene-only saves.  Any failure (missing
    entry, unreadable file) yields ``None`` — chats are optional data.
    '''
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if PROJECT_CHATS_ENTRY not in zf.namelist():
                return None
            payload = json.loads(zf.read(PROJECT_CHATS_ENTRY))
    except (OSError, zipfile.BadZipFile, json.JSONDecodeError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def load_project(path: Path) -> Project:
    '''Load a project from a ZIP-container file.

    Supports the current v1 schema with no migrations.  Legacy plain-JSON
    files (pre-1.0) are detected by their PK-magic and rejected.

    Args:
        path: Source ``*.bgp`` (or legacy ``*.json``) path.

    Returns:
        Validated project instance.

    Raises:
        ProjectIOError: If the file is missing, unreadable, not a BrickGen
            project, or contains invalid values.
    '''
    path = path.expanduser().resolve()
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ProjectIOError(f"Cannot read project file {path}: {exc}") from exc

    # --- Container detection ---
    if raw_bytes[:4] != b"PK\x03\x04":
        try:
            text = raw_bytes.decode("utf-8").lstrip()
        except UnicodeDecodeError:
            raise ProjectIOError(f"{path} is not a BrickGen project file") from None
        if text.startswith("{"):
            raise ProjectIOError(
                f"{path} is a legacy plain-JSON project (pre-1.0 schema); "
                "BrickGen 1.0 only opens .bgp containers"
            )
        raise ProjectIOError(f"{path} is not a BrickGen project file")

    # --- ZIP parsing ---
    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if PROJECT_JSON_ENTRY not in names:
                raise ProjectIOError(f"{path} is not a BrickGen project container")

            # mimetype check (optional but must match if present)
            if "mimetype" in names:
                mime_content = zf.read("mimetype")
                if mime_content.decode("utf-8", errors="replace") != PROJECT_MIMETYPE:
                    raise ProjectIOError(
                        f"{path} mimetype mismatch: expected {PROJECT_MIMETYPE!r}, "
                        f"got {mime_content.decode('utf-8', errors='replace')!r}"
                    )

            payload = json.loads(zf.read(PROJECT_JSON_ENTRY))
    except zipfile.BadZipFile:
        raise ProjectIOError(f"{path} is not a valid ZIP file") from None
    except json.JSONDecodeError as exc:
        raise ProjectIOError(f"Invalid project in {path}: {exc}") from exc
    except ProjectIOError:
        raise

    if not isinstance(payload, dict):
        raise ProjectIOError(f"Invalid project structure in {path}")

    # --- Schema validation (no migrations) ---
    schema = payload.get(PROJECT_SCHEMA_KEY)
    if not isinstance(schema, dict):
        raise ProjectIOError(f"{path} is not a {PROJECT_SCHEMA_NAME} project")

    if schema.get("name") != PROJECT_SCHEMA_NAME:
        raise ProjectIOError(f"{path} is not a {PROJECT_SCHEMA_NAME} project")

    version = schema.get("version")
    if isinstance(version, bool) or not isinstance(version, int):
        version_repr = repr(version)
        raise ProjectIOError(
            f"{path} has unsupported project schema version {version_repr}; "
            f"expected {PROJECT_SCHEMA_VERSION}"
        )
    if version != PROJECT_SCHEMA_VERSION:
        raise ProjectIOError(
            f"{path} has unsupported project schema version {version!r}; "
            f"expected {PROJECT_SCHEMA_VERSION}"
        )

    payload = {k: v for k, v in payload.items() if k != PROJECT_SCHEMA_KEY}

    try:
        project = Project.model_validate(payload)
    except Exception as exc:  # noqa: BLE001 - pydantic wraps its own hierarchy
        raise ProjectIOError(f"Invalid project in {path}: {exc}") from exc

    logger.info("Project loaded from %s (%d blocks)", path, len(project.blocks))
    return project


def read_thumbnail(path: Path) -> bytes | None:
    '''Read the thumbnail PNG from a BrickGen project container.

    Args:
        path: Source ``*.bgp`` path.

    Returns:
        Thumbnail PNG bytes, or ``None`` when no thumbnail entry exists.

    Raises:
        ProjectIOError: When the file is not a valid BrickGen container.
    '''
    path = path.expanduser().resolve()
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ProjectIOError(f"Cannot read project file {path}: {exc}") from exc

    # --- Container detection (same logic as load_project) ---
    if raw_bytes[:4] != b"PK\x03\x04":
        try:
            text = raw_bytes.decode("utf-8").lstrip()
        except UnicodeDecodeError:
            raise ProjectIOError(f"{path} is not a BrickGen project file") from None
        if text.startswith("{"):
            raise ProjectIOError(
                f"{path} is a legacy plain-JSON project (pre-1.0 schema); "
                "BrickGen 1.0 only opens .bgp containers"
            )
        raise ProjectIOError(f"{path} is not a BrickGen project file")

    try:
        with zipfile.ZipFile(path, "r") as zf:
            names = zf.namelist()
            if PROJECT_JSON_ENTRY not in names:
                raise ProjectIOError(f"{path} is not a BrickGen project container")

            if PROJECT_THUMBNAIL_ENTRY not in names:
                return None

            return zf.read(PROJECT_THUMBNAIL_ENTRY)
    except zipfile.BadZipFile:
        raise ProjectIOError(f"{path} is not a valid ZIP file") from None
    except ProjectIOError:
        raise


def load_chats(path: Path) -> dict | None:
    '''Read the project-bound chat history from a BrickGen container.

    Args:
        path: Source ``*.bgp`` path.

    Returns:
        The raw ``chats.json`` payload (validated by the caller, see
        ``services.ai.chat_models.from_container``), or ``None`` when the
        container carries no chats entry.

    Raises:
        ProjectIOError: When the file is not a valid BrickGen container.
    '''
    path = path.expanduser().resolve()
    try:
        raw_bytes = path.read_bytes()
    except OSError as exc:
        raise ProjectIOError(f"Cannot read project file {path}: {exc}") from exc

    if raw_bytes[:4] != b"PK\x03\x04":
        return None  # legacy plain-JSON / non-container: no chats
    try:
        with zipfile.ZipFile(path, "r") as zf:
            if PROJECT_CHATS_ENTRY not in zf.namelist():
                return None
            payload = json.loads(zf.read(PROJECT_CHATS_ENTRY))
    except zipfile.BadZipFile:
        raise ProjectIOError(f"{path} is not a valid ZIP file") from None
    except json.JSONDecodeError as exc:
        logger.warning("Chats entry in %s is not valid JSON: %s", path, exc)
        return None
    return payload if isinstance(payload, dict) else None
