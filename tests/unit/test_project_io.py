'''
File:   test_project_io.py
Brief:  Unit tests for ZIP-container project save/load (schema v1).
Author: Mistress-Lukutar
Date:   2026-11-25
Version: v1.0.0
'''

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from brickgen.core.exceptions import ProjectIOError
from brickgen.core.models import BlockSettings
from brickgen.core.project import (
    BlockInstance,
    ExportSettings,
    PrintBedSettings,
    PrintPiece,
    PrintToolsSettings,
    Project,
    ViewSettings,
)
from brickgen.services.project_io import (
    PROJECT_JSON_ENTRY,
    PROJECT_MIMETYPE,
    PROJECT_SCHEMA_NAME,
    PROJECT_SCHEMA_VERSION,
    PROJECT_THUMBNAIL_ENTRY,
    load_project,
    read_thumbnail,
    save_project,
)

# ------------------------------------------------------------------ helpers

_MIME_BYTES = PROJECT_MIMETYPE.encode("utf-8")


def _zip_mimetype(zf: zipfile.ZipFile) -> None:
    '''Write the mimetype entry to *zf*.'''
    zf.writestr("mimetype", _MIME_BYTES, compress_type=zipfile.ZIP_STORED)


_FAKE_PNG = (
    b"\x89PNG\r\n\x1a\n"  # PNG signature
    b"\x00\x00\x00\rIHDR"  # IHDR chunk
    b"\x00\x00\x00\x01"  # width=1
    b"\x00\x00\x00\x01"  # height=1
    b"\x08\x02\x00\x00\x00\x90wS\xde"  # remaining IHDR bytes
    b"\x00\x00\x00\x0cIDATx\x9cc\x00\x01\x00\x00\x05\x00\x01\r\n\xb4"
    b"\x00\x00\x00\x00IEND\xaeB`\x82"  # trailing chunks
)


def _build_valid_project() -> Project:
    '''Build a full-featured Project for roundtrip testing.'''
    return Project(
        settings=BlockSettings(
            unit_size=4.0,
            wall_thickness=0.8,
            block_height=3.5,
            clearance_xy=-0.25,
            clearance_z=0.2,
            pins_enabled=True,
            tubes_enabled=True,
        ),
        blocks=[
            BlockInstance(
                cells_x=2,
                cells_y=4,
                position_x=10.0,
                position_y=5.0,
                color="#ff3300",
                quantity=12,
                sloped_cells=[[0, 0, "+X", 1]],
            ),
            BlockInstance(
                cells_x=1,
                cells_y=1,
                position_x=-3.0,
                position_y=7.5,
                color="#00aaff",
                quantity=3,
            ),
        ],
    )


def _save_to_bgp(proj: Project, tmp_path: Path, name: str = "project.bgp") -> Path:
    '''Save *proj* to a .bgp file and return the path.'''
    path = tmp_path / name
    save_project(proj, path)
    return path


def _build_minimal_payload() -> dict:
    '''Build the minimal valid Project payload (matching old test:40-69).'''
    return {
        "settings": {
            "unit_size": 4.0,
            "wall_thickness": 0.8,
            "block_height": 3.5,
            "clearance_xy": -0.25,
            "clearance_z": 0.2,
            "pins_enabled": True,
            "tubes_enabled": True,
        },
        "blocks": [
            {
                "cells_x": 2,
                "cells_y": 4,
                "position_x": 10.0,
                "position_y": 5.0,
                "color": "#ff3300",
                "quantity": 12,
                "sloped_cells": [[0, 0, "+X", 1]],
            },
            {
                "cells_x": 1,
                "cells_y": 1,
                "position_x": -3.0,
                "position_y": 7.5,
                "color": "#00aaff",
                "quantity": 3,
            },
        ],
    }


# ------------------------------------------------------- container structure

def test_container_namelist_no_thumbnail(tmp_path: Path) -> None:
    '''ZIP namelist must be ["mimetype", "project.json"] when no thumbnail.'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        assert zf.namelist() == [
            "mimetype",
            PROJECT_JSON_ENTRY,
        ]


def test_container_namelist_with_thumbnail(tmp_path: Path) -> None:
    '''ZIP namelist includes "thumbnail.png" when thumbnail_png is provided.'''
    proj = _build_valid_project()
    path = tmp_path / "project.bgp"
    save_project(proj, path, thumbnail_png=_FAKE_PNG)
    with zipfile.ZipFile(path, "r") as zf:
        assert zf.namelist() == [
            "mimetype",
            PROJECT_JSON_ENTRY,
            PROJECT_THUMBNAIL_ENTRY,
        ]


def test_container_mimetype_content(tmp_path: Path) -> None:
    '''The mimetype entry must contain exactly PROJECT_MIMETYPE.'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        mime_data = zf.read("mimetype")
        assert mime_data.decode("utf-8") == PROJECT_MIMETYPE


def test_container_mimetype_stored(tmp_path: Path) -> None:
    '''The mimetype entry must use ZIP_STORED (not deflated).'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        info = zf.getinfo("mimetype")
        assert info.compress_type == zipfile.ZIP_STORED


def test_container_project_json_deflated(tmp_path: Path) -> None:
    '''The project.json entry must use ZIP_DEFLATED.'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        info = zf.getinfo(PROJECT_JSON_ENTRY)
        assert info.compress_type == zipfile.ZIP_DEFLATED


def test_container_project_json_compact_and_schema_placement(tmp_path: Path) -> None:
    '''project.json bytes must start with compact schema header.'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        raw = zf.read(PROJECT_JSON_ENTRY)
        expected_start = (
            b'{"schema":{"name":"brickgen-project","version":1}'
        )
        assert raw.startswith(expected_start), (
            f"project.json must be compact JSON with schema first; "
            f"got: {raw[:80]}"
        )


def test_container_project_json_parses_payload(tmp_path: Path) -> None:
    '''project.json must parse as the payload minus the schema key.'''
    proj = _build_valid_project()
    path = _save_to_bgp(proj, tmp_path)
    with zipfile.ZipFile(path, "r") as zf:
        raw = zf.read(PROJECT_JSON_ENTRY)
        parsed = json.loads(raw)
        assert parsed["schema"]["name"] == PROJECT_SCHEMA_NAME
        assert parsed["schema"]["version"] == PROJECT_SCHEMA_VERSION
        # All six data sections present
        for key in ("settings", "blocks", "print_layout", "assemble", "view", "export"):
            assert key in parsed, f"Missing key {key!r} in container payload"


# --------------------------------------------------------- roundtrip equality

def test_roundtrip_full_project(tmp_path: Path) -> None:
    '''A full project with blocks/print_layout/view/export/assemble must
    survive save/load unchanged.'''
    proj = _build_valid_project()
    proj.view.grid_enabled = True
    proj.view.grid_scale = 2.0
    proj.export = ExportSettings(format="3MF", tolerance=0.25, per_bed_files=False)
    proj.print_layout.beds = PrintBedSettings(
        count=2, width=180.0, depth=250.0, gap=2.5
    )
    proj.print_layout.pieces = [
        PrintPiece(
            block_uid=proj.blocks[0].uid,
            bed=0,
            position_x=50.0,
            position_y=30.0,
            flipped=False,
            rotated90=True,
        ),
    ]

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)

    # Settings match exactly
    assert loaded.settings.model_dump() == proj.settings.model_dump()
    # Blocks match exactly
    assert len(loaded.blocks) == len(proj.blocks)
    for i in range(len(proj.blocks)):
        assert loaded.blocks[i].model_dump() == proj.blocks[i].model_dump()
    # View survives
    assert loaded.view.grid_enabled is True
    assert loaded.view.grid_scale == 2.0
    # Export survives
    assert loaded.export.format == "3MF"
    assert loaded.export.tolerance == 0.25
    assert loaded.export.per_bed_files is False
    # Print layout survives
    assert loaded.print_layout.beds.count == 2
    assert len(loaded.print_layout.pieces) == 1
    assert loaded.print_layout.pieces[0].flipped is False
    assert loaded.print_layout.pieces[0].rotated90 is True


def test_roundtrip_empty_project(tmp_path: Path) -> None:
    '''A project with zero blocks must round-trip cleanly.'''
    proj = Project()
    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert len(loaded.blocks) == 0
    assert loaded.settings.model_dump() == proj.settings.model_dump()


# ------------------------------------------------------- invalid-color rejection

def test_invalid_color_rejected(tmp_path: Path) -> None:
    '''A container with an invalid block color must raise ProjectIOError.'''
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": {},
        "blocks": [{"cells_x": 2, "cells_y": 2, "color": "red"}],
    }
    path = tmp_path / "bad_color.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="Invalid project"):
        load_project(path)


# -------------------------------------------------------- missing-file rejection

def test_missing_file_raises(tmp_path: Path) -> None:
    '''Loading a nonexistent file must raise ProjectIOError.'''
    with pytest.raises(ProjectIOError):
        load_project(tmp_path / "no_such_file.bgp")


# ------------------------------------------------------- broken/foreign content

def test_non_json_garbage_raises(tmp_path: Path) -> None:
    '''A plain file starting with non-JSON characters must raise.'''
    path = tmp_path / "garbage.txt"
    path.write_bytes(b"This is not JSON or ZIP")
    with pytest.raises(ProjectIOError, match="not a BrickGen project file"):
        load_project(path)


def test_pk_magic_garbage_raises(tmp_path: Path) -> None:
    '''PK magic followed by random bytes must raise "not a valid ZIP file".'''
    path = tmp_path / "bad_zip.bgp"
    path.write_bytes(b"PK\x03\x04" + b"\x00\x11\x22\x33\x44\x55")
    with pytest.raises(ProjectIOError, match="not a valid ZIP file"):
        load_project(path)


def test_zip_without_project_json_raises(tmp_path: Path) -> None:
    '''A valid ZIP missing project.json must raise.'''
    path = tmp_path / "empty.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr("readme.txt", b"hello", compress_type=zipfile.ZIP_STORED)
    with pytest.raises(ProjectIOError, match="not a BrickGen project container"):
        load_project(path)


def test_mimetype_mismatch_raises(tmp_path: Path) -> None:
    '''A ZIP with wrong mimetype must raise ProjectIOError.'''
    path = tmp_path / "wrong_mime.bgp"
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": {},
        "blocks": [],
    }
    with zipfile.ZipFile(path, "w") as zf:
        zf.writestr(
            "mimetype",
            b"application/octet-stream",
            compress_type=zipfile.ZIP_STORED,
        )
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="mimetype mismatch"):
        load_project(path)


def test_wrong_schema_name_raises(tmp_path: Path) -> None:
    '''A container with wrong schema name must raise.'''
    path = tmp_path / "other.bgp"
    payload = {
        "schema": {"name": "some-other-tool", "version": 1},
        "settings": {},
        "blocks": [],
    }
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="is not a brickgen-project project"):
        load_project(path)


def test_version_int_2_raises(tmp_path: Path) -> None:
    '''version=2 must raise "unsupported project schema version".'''
    path = tmp_path / "v2.bgp"
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 2},
        "settings": {},
        "blocks": [],
    }
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="unsupported project schema version"):
        load_project(path)


def test_version_string_raises(tmp_path: Path) -> None:
    '''version="1" (string) must raise "unsupported project schema version".'''
    path = tmp_path / "v_str.bgp"
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": "1"},
        "settings": {},
        "blocks": [],
    }
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="unsupported project schema version"):
        load_project(path)


def test_version_bool_raises(tmp_path: Path) -> None:
    '''version=true (bool!) must raise "unsupported project schema version".'''
    path = tmp_path / "v_bool.bgp"
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": True},
        "settings": {},
        "blocks": [],
    }
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="unsupported project schema version"):
        load_project(path)


# ------------------------------------------------------ legacy JSON rejection

def test_legacy_plain_json_rejected(tmp_path: Path) -> None:
    '''A legacy plain-JSON file (schema v12 payload) must raise with "legacy".'''
    legacy_payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 12},
        "settings": {"unit_size": 4.0},
        "blocks": [{"cells_x": 2, "cells_y": 2}],
    }
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy_payload), encoding="utf-8")
    with pytest.raises(ProjectIOError, match="legacy"):
        load_project(path)


def test_legacy_schemaless_preset_rejected(tmp_path: Path) -> None:
    '''A legacy schema-less settings preset (starts with "{") must raise "legacy".'''
    legacy = {
        "cells_x": 4,
        "cells_y": 2,
        "block_height": 4.5,
        "unit_size": 4.0,
        "wall_thickness": 0.8,
        "clearance_xy": -0.25,
        "clearance_z": 0.2,
    }
    path = tmp_path / "legacy_preset.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ProjectIOError, match="legacy"):
        load_project(path)


# ------------------------------------------ invalid payload in valid container

def test_invalid_payload_in_container_raises(tmp_path: Path) -> None:
    '''A valid container with an invalid block (bad color) must raise.'''
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": {},
        "blocks": [{"cells_x": 2, "cells_y": 2, "color": "green"}],
    }
    path = tmp_path / "bad_payload.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="Invalid project"):
        load_project(path)


def test_invalid_nested_payload_raises(tmp_path: Path) -> None:
    '''A valid container with invalid nested model data must raise.'''
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": {},
        "blocks": [],
        "print_layout": {
            "beds": {"count": 0},  # count must be >= 1
            "pieces": [],
        },
    }
    path = tmp_path / "bad_nested.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="Invalid project"):
        load_project(path)


# -------------------------------------------------------- atomic save

def test_atomic_save_success_no_tmp(tmp_path: Path) -> None:
    '''A successful save must leave no *.tmp file next to the destination.'''
    proj = _build_valid_project()
    path = tmp_path / "project.bgp"
    save_project(proj, path)
    tmp_name = path.with_name(path.name + ".tmp")
    assert not tmp_name.exists(), f"Temp file {tmp_name} should not exist after success"


def test_atomic_save_failure_no_tmp(tmp_path: Path) -> None:
    '''When the parent of the target path is an existing FILE, save must raise
    and leave no tmp behind.'''
    proj = _build_valid_project()
    # Make path.parent (tmp_path / "sub") an existing file so mkdir(parents=True)
    # fails when trying to create directories under it.
    sub_file = tmp_path / "sub"
    sub_file.write_text("not a directory", encoding="utf-8")
    path = sub_file / "project.bgp"

    with pytest.raises(ProjectIOError):
        save_project(proj, path)

    tmp_name = path.with_name(path.name + ".tmp")
    assert not tmp_name.exists(), f"Temp file {tmp_name} should not exist after failure"


# --------------------------------------------------------- thumbnail tests

def test_read_thumbnail_with_bytes(tmp_path: Path) -> None:
    '''Saving with thumbnail_png bytes must make read_thumbnail return them.'''
    proj = _build_valid_project()
    path = tmp_path / "project.bgp"
    save_project(proj, path, thumbnail_png=_FAKE_PNG)
    thumb = read_thumbnail(path)
    assert thumb is not None
    assert thumb == _FAKE_PNG


def test_read_thumbnail_without_bytes(tmp_path: Path) -> None:
    '''Saving without thumbnail must make read_thumbnail return None.'''
    proj = _build_valid_project()
    path = tmp_path / "project.bgp"
    save_project(proj, path)  # no thumbnail_png arg
    assert read_thumbnail(path) is None


def test_read_thumbnail_legacy_json_raises(tmp_path: Path) -> None:
    '''read_thumbnail on a legacy plain-JSON file must raise ProjectIOError.'''
    legacy = {"schema": {"name": PROJECT_SCHEMA_NAME, "version": 1}, "blocks": []}
    path = tmp_path / "legacy.json"
    path.write_text(json.dumps(legacy), encoding="utf-8")
    with pytest.raises(ProjectIOError, match="legacy"):
        read_thumbnail(path)


# ----------------------------------------------- view/export/tools roundtrip

def test_view_settings_roundtrip(tmp_path: Path) -> None:
    '''Custom per-project view settings survive save/load unchanged.'''
    proj = _build_valid_project()
    proj.view.grid_enabled = True
    proj.view.grid_scale = 5.0
    proj.view.grid_snap = True
    proj.view.placement_grid_enabled = True
    proj.view.quantity_labels_enabled = True
    proj.view.quantity_label_position = "top"

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert loaded.view == proj.view


def test_view_gizmo_roundtrip(tmp_path: Path) -> None:
    '''show_gizmo flags on both view settings survive save/load.'''
    proj = _build_valid_project()
    proj.view.show_gizmo = False
    proj.assemble.view.show_gizmo = False

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert loaded.view.show_gizmo is False
    assert loaded.assemble.view.show_gizmo is False


def test_export_settings_roundtrip(tmp_path: Path) -> None:
    '''The per-project export settings survive a save/load roundtrip.'''
    proj = _build_valid_project()
    proj.export = ExportSettings(format="3MF", tolerance=0.25, per_bed_files=False)

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert loaded.export == proj.export


def test_tools_state_roundtrip(tmp_path: Path) -> None:
    '''Custom placement tools state survives save/load unchanged.'''
    proj = _build_valid_project()
    # Set enough beds so auto_from/auto_to are not clamped by the validator.
    proj.print_layout.beds = PrintBedSettings(count=5)
    proj.print_layout.tools = PrintToolsSettings(
        auto_from=2,
        auto_to=3,
        distribute_by_color=False,
        distribute_evenly=False,
    )

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert loaded.print_layout.tools == proj.print_layout.tools


def test_print_layout_pieces_roundtrip(tmp_path: Path) -> None:
    '''Print-layout pieces with explicit positions survive save/load.'''
    proj = _build_valid_project()
    piece = PrintPiece(
        block_uid=proj.blocks[0].uid,
        bed=0,
        position_x=50.0,
        position_y=30.0,
        flipped=True,
        rotated90=False,
    )
    proj.print_layout.pieces = [piece]
    proj.print_layout.beds = PrintBedSettings(
        count=1, width=220.0, depth=220.0, gap=1.0
    )

    path = _save_to_bgp(proj, tmp_path)
    loaded = load_project(path)
    assert len(loaded.print_layout.pieces) == 1
    assert loaded.print_layout.pieces[0].block_uid == piece.block_uid
    assert loaded.print_layout.pieces[0].bed == 0
    assert loaded.print_layout.pieces[0].position_x == 50.0
    assert loaded.print_layout.pieces[0].position_y == 30.0
    assert loaded.print_layout.pieces[0].flipped is True
    assert loaded.print_layout.pieces[0].rotated90 is False


# ------------------------------------------------------- defaults in payload

def test_missing_view_key_in_payload(tmp_path: Path) -> None:
    '''A container whose project.json lacks the "view" key loads with defaults.'''
    # Build a container that omits view/assemble/export (Pydantic defaults)
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": {},
        "blocks": [],
        "print_layout": {"beds": {}, "pieces": []},
    }
    path = tmp_path / "partial.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    loaded = load_project(path)
    # Pydantic default_factory produces correct defaults
    assert loaded.view == ViewSettings()
    assert loaded.export == ExportSettings()


def test_invalid_section_type_raises(tmp_path: Path) -> None:
    '''A container whose project.json has an invalid section type (None)
    must yield "Invalid project".'''
    payload = {
        "schema": {"name": PROJECT_SCHEMA_NAME, "version": 1},
        "settings": None,  # should be a dict
        "blocks": [],
    }
    path = tmp_path / "bad_section.bgp"
    with zipfile.ZipFile(path, "w") as zf:
        _zip_mimetype(zf)
        zf.writestr(
            PROJECT_JSON_ENTRY,
            json.dumps(payload),
            compress_type=zipfile.ZIP_DEFLATED,
        )
    with pytest.raises(ProjectIOError, match="Invalid project"):
        load_project(path)
