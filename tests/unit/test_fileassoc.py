'''
File:   test_fileassoc.py
Brief:  Unit tests for per-user Windows file association (HKCU).
Author: Mistress-Lukutar
Date:   2026-11-25
Version: v1.0.0
'''

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from brickgen.core.exceptions import BrickGenError
from brickgen.services import fileassoc

# Import the actual key paths from fileassoc so tests match production.
_PROGID_KEY = fileassoc._PROGID_KEY  # noqa: SLF001
_EXT_KEY = fileassoc._EXT_KEY  # noqa: SLF001


# ====================================================================== fake winreg

class _FakeWinreg:
    '''Minimal in-memory registry store for testing fileassoc functions.'''

    KEY_WRITE = 0x20006
    KEY_READ = 0x20019
    HKEY_CURRENT_USER = object()  # sentinel; identity-checked
    REG_SZ = 1  # Windows registry string type

    def __init__(self) -> None:
        self._data: dict[str, str] = {}  # key_path -> value

    def CreateKeyEx(self, root, path: str, _reserved, access):
        """Context manager that creates/opens a key for writing."""
        return _RegOpCtx(self, path)

    def SetValueEx(self, handle, _value_name, _reserved, vtype, value):
        """Store a value under the handle's path."""
        self._data[handle._path] = value  # type: ignore[attr-defined]

    def QueryValueEx(self, handle, _value_name):
        """Return (value, type) for the handle's path."""
        val = self._data.get(handle._path)  # type: ignore[attr-defined]
        if val is None:
            raise FileNotFoundError(handle._path)  # type: ignore[arg-type]
        return val, 1  # REG_SZ

    def DeleteKey(self, _root, path: str):
        """Delete a registry key (remove from store)."""
        if path not in self._data and not any(
            k.startswith(path + "\\") for k in self._data
        ):
            raise FileNotFoundError(path)
        suffix = path + "\\"
        keys_to_remove = [k for k in self._data if k == path or k.startswith(suffix)]
        for k in keys_to_remove:
            del self._data[k]

    def OpenKey(self, root, path: str, _reserved, access):
        """Return a context manager for read queries."""
        return _RegOpenCtx(self, path)


class _RegOpCtx:
    """Thin context-manager wrapper around the fake registry."""

    def __init__(self, fake: _FakeWinreg, path: str) -> None:
        self._fake = fake
        self._path = path

    def __enter__(self) -> "_RegOpCtx":
        return self

    def __exit__(self, *args) -> None:
        pass


class _RegOpenCtx:
    """Context manager for OpenKey (read-only queries)."""

    def __init__(self, fake: _FakeWinreg, path: str) -> None:
        self._fake = fake
        self._path = path

    def __enter__(self) -> "_RegOpenCtx":
        return self

    def __exit__(self, *args) -> None:
        pass


def fake_openkey(fake: _FakeWinreg, root, path: str, _reserved, access):
    """Return a context manager for read queries."""
    return _RegOpenCtx(fake, path)


# ===================================================================== fixtures

@pytest.fixture()
def fake_winreg():
    '''Provide a mock winreg module and patch fileassoc to use it.'''
    fr = _FakeWinreg()
    with patch.object(fileassoc, "winreg", fr):
        with patch.object(fileassoc, "_on_windows", True):
            yield fr


@pytest.fixture()
def fake_icon_path():
    '''Return a mock icon path for _icon_path().'''
    p = Path("/fake/icon.ico")
    with patch.object(fileassoc, "_icon_path", return_value=p):
        yield p


# ====================================================================== tests

class TestAssociate:
    """associate() writes the four HKCU keys with expected values."""

    def test_associate_writes_progid_name(self, fake_winreg):
        fileassoc.associate()
        assert fake_winreg._data.get(_PROGID_KEY) == "BrickGen Project"

    def test_associate_writes_default_icon(self, fake_winreg, fake_icon_path):
        fileassoc.associate()
        expected = str(fake_icon_path)
        assert fake_winreg._data.get(f"{_PROGID_KEY}\\DefaultIcon") == expected

    def test_associate_writes_command_with_pythonw(self, fake_winreg):
        fileassoc.associate()
        cmd = fake_winreg._data.get(
            f"{_PROGID_KEY}\\shell\\open\\command"
        )
        assert cmd is not None
        assert "pythonw.exe" in cmd or "python.exe" in cmd
        assert "-m brickgen.gui.app" in cmd
        assert '"%1"' in cmd

    def test_associate_writes_extension_mapping(self, fake_winreg):
        fileassoc.associate()
        assert fake_winreg._data.get(_EXT_KEY) == (
            "BrickGen.Project.1"
        )


class TestIsAssociated:
    """is_associated() reflects registry state."""

    def test_false_before_associate(self, fake_winreg):
        assert fileassoc.is_associated() is False

    def test_true_after_associate(self, fake_winreg):
        fileassoc.associate()
        assert fileassoc.is_associated() is True

    def test_false_when_extension_mismatched(self, fake_winreg):
        # Manually set a wrong ProgID for .bgp.
        fake_winreg._data[_EXT_KEY] = "SomeOther.Program.1"
        assert fileassoc.is_associated() is False

    def test_false_when_command_key_missing(self, fake_winreg):
        # Set the extension mapping but skip writing the command key.
        fake_winreg._data[_EXT_KEY] = "BrickGen.Project.1"
        assert fileassoc.is_associated() is False


class TestDisassociate:
    """disassociate() removes keys and is idempotent."""

    def test_disassociate_removes_keys(self, fake_winreg):
        fileassoc.associate()
        # Sanity: keys exist before disassociate.
        assert _EXT_KEY in fake_winreg._data
        assert (
            f"{_PROGID_KEY}\\shell\\open\\command"
            in fake_winreg._data
        )

        fileassoc.disassociate()
        assert _EXT_KEY not in fake_winreg._data
        assert (
            f"{_PROGID_KEY}\\shell\\open\\command"
            not in fake_winreg._data
        )

    def test_disassociate_after_is_associated(self, fake_winreg):
        fileassoc.associate()
        assert fileassoc.is_associated() is True
        fileassoc.disassociate()
        assert fileassoc.is_associated() is False

    def test_disassociate_idempotent(self, fake_winreg):
        fileassoc.associate()
        fileassoc.disassociate()
        # Second call should not raise.
        fileassoc.disassociate()

    def test_disassociate_partial_keys(self, fake_winreg):
        # Only the extension key exists; ProgID keys are absent.
        fake_winreg._data[_EXT_KEY] = "BrickGen.Project.1"
        fileassoc.disassociate()  # should not raise
        assert _EXT_KEY not in fake_winreg._data


class TestNonWindows:
    """Non-Windows guard raises BrickGenError."""

    def test_associate_raises_on_non_windows(self, fake_winreg):
        with patch.object(fileassoc, "_on_windows", False):
            with pytest.raises(BrickGenError, match="only supported on Windows"):
                fileassoc.associate()

    def test_disassociate_raises_on_non_windows(self, fake_winreg):
        with patch.object(fileassoc, "_on_windows", False):
            with pytest.raises(BrickGenError, match="only supported on Windows"):
                fileassoc.disassociate()

    def test_is_associated_returns_false_on_non_windows(self, fake_winreg):
        with patch.object(fileassoc, "_on_windows", False):
            assert fileassoc.is_associated() is False


class TestConstants:
    """Module-level constants are correct."""

    def test_assoc_progid(self):
        assert fileassoc.ASSOC_PROGID == "BrickGen.Project.1"

    def test_assoc_extension(self):
        assert fileassoc.ASSOC_EXTENSION == ".bgp"
