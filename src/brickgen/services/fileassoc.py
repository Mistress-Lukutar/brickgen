'''
File:   fileassoc.py
Brief:  Per-user Windows file association for .bgp project files (HKCU only).
Author: Mistress-Lukutar
Date:   2026-11-25
Version: v1.0.0
'''

from __future__ import annotations

import ctypes
import sys
from pathlib import Path

try:
    import winreg  # noqa: F401 - only available on Windows
except ImportError:
    winreg = None  # type: ignore[assignment,misc]

from brickgen.core.exceptions import BrickGenError

# ------------------------------------------------------------------ constants
ASSOC_PROGID = "BrickGen.Project.1"
"""Programmatic identifier for the BrickGen project file type."""

ASSOC_EXTENSION = ".bgp"
"""File extension managed by this module."""

_FRIENDLY_NAME = "BrickGen Project"
"""Human-readable name shown in Windows Settings / Open With dialogs."""

# Platform guard: True only when running on Windows.
_on_windows = sys.platform == "win32" and winreg is not None

# ------------------------------------------------------------------ helpers


def _icon_path() -> Path | None:
    '''Resolve the package icon resource to a real filesystem path.

    Returns:
        Resolved ``Path`` to ``icon.ico``, or ``None`` when the resource
        is missing (silently — packaging may omit it in dev builds).
    '''
    if not _on_windows:
        return None
    try:
        from importlib.resources import as_file
        from importlib.resources import files as res_files

        resource = res_files("brickgen").joinpath("data", "icon.ico")
        if isinstance(resource, Path):
            # Editable installs expose a plain filesystem path without
            # the Traversable API (.as_file() raises AttributeError).
            return resource if resource.is_file() else None
        with as_file(resource) as ctx:
            return Path(ctx)
    except Exception:  # noqa: BLE001 - icon is optional
        return None


def _gui_command() -> str:
    '''Build the shell command that opens .bgp files with BrickGen GUI.

    Uses ``pythonw.exe`` (no console window) when available; falls back
    to ``python.exe``. The ``"%1"`` argument is replaced by Windows with
    the path of the clicked file.

    Returns:
        Shell command string, e.g.:
        ``"C:\\...\\pythonw.exe" -m brickgen.gui.app "%1"``
    '''
    exe_dir = Path(sys.executable).parent
    pythonw = exe_dir / "pythonw.exe"
    if pythonw.is_file():
        exe = str(pythonw)
    else:
        exe = sys.executable
    return f'"{exe}" -m brickgen.gui.app "%1"'


# ------------------------------------------------------------------ public API

# Registry keys under HKCU\Software\Classes (per-user, no admin).
_REG_BASE = "Software\\Classes"
_PROGID_KEY = f"{_REG_BASE}\\{ASSOC_PROGID}"
_EXT_KEY = f"{_REG_BASE}\\{ASSOC_EXTENSION}"


def associate() -> None:
    '''Register .bgp file association under ``HKCU\\Software\\Classes``.

    Creates four registry entries (programmatic identifier, default icon,
    open command, file-extension mapping) so that double-clicking a ``.bgp``
    file launches BrickGen with that file.

    Per-user keys require no elevation; Windows may still ask the user to
    confirm BrickGen as the *default* app in Settings (Windows 10/11
    behaviour).

    Raises:
        BrickGenError: When not running on Windows.
    '''
    if not _on_windows:
        raise BrickGenError("File association is only supported on Windows.")

    assert winreg is not None  # noqa: S101 - guarded above

    root = winreg.HKEY_CURRENT_USER

    # ProgID friendly name.
    with winreg.CreateKeyEx(root, _PROGID_KEY, 0, winreg.KEY_WRITE) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, _FRIENDLY_NAME)

    # DefaultIcon (optional — skip silently when icon is missing).
    icon = _icon_path()
    if icon is not None:
        with winreg.CreateKeyEx(root, f"{_PROGID_KEY}\\DefaultIcon", 0,
                                winreg.KEY_WRITE) as key:
            winreg.SetValueEx(key, "", 0, winreg.REG_SZ, str(icon))

    # Shell open command.
    cmd = _gui_command()
    with winreg.CreateKeyEx(root, f"{_PROGID_KEY}\\shell\\open\\command", 0,
                            winreg.KEY_WRITE) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, cmd)

    # File-extension mapping → ProgID.
    with winreg.CreateKeyEx(root, _EXT_KEY, 0, winreg.KEY_WRITE) as key:
        winreg.SetValueEx(key, "", 0, winreg.REG_SZ, ASSOC_PROGID)

    # Notify the shell that file-association changed (non-fatal).
    try:
        shell32 = ctypes.windll.shell32  # type: ignore[attr-defined]
        # SHCNE_ASSOCCHANGED = 0x08000000, SHCNF_IDLIST = 0x1000
        shell32.SHChangeNotify(0x08000000, 0x1000, None, None)
    except Exception:  # noqa: BLE001 - notification is best-effort
        pass


def disassociate() -> None:
    '''Remove the .bgp file association from ``HKCU\\Software\\Classes``.

    Deletes the extension mapping and the ProgID tree bottom-up. Missing
    keys are silently ignored (idempotent on repeated calls).

    Raises:
        BrickGenError: When not running on Windows.
    '''
    if not _on_windows:
        raise BrickGenError("File association is only supported on Windows.")

    assert winreg is not None  # noqa: S101 - guarded above

    root = winreg.HKEY_CURRENT_USER

    # Delete leaf keys bottom-up so we never try to delete a non-empty key.
    for subkey in (
        f"{_PROGID_KEY}\\shell\\open\\command",
        f"{_PROGID_KEY}\\shell\\open",
        f"{_PROGID_KEY}\\shell",
        f"{_PROGID_KEY}\\DefaultIcon",
        _PROGID_KEY,
    ):
        try:
            winreg.DeleteKey(root, subkey)
        except FileNotFoundError:
            pass

    # Extension mapping (and any subkeys beneath it).
    try:
        winreg.DeleteKey(root, _EXT_KEY)
    except FileNotFoundError:
        pass


def is_associated() -> bool:
    '''Check whether ``.bgp`` files are associated with BrickGen.

    Returns ``False`` on non-Windows platforms. On Windows the function
    verifies that the ``.bgp`` registry key points to our ProgID and that
    the ProgID's ``shell\\open\\command`` value exists.

    Returns:
        ``True`` when both the extension mapping and command key are present;
        ``False`` otherwise (including when the icon is missing).
    '''
    if not _on_windows:
        return False

    assert winreg is not None  # noqa: S101 - guarded above

    root = winreg.HKEY_CURRENT_USER

    try:
        with winreg.OpenKey(root, _EXT_KEY, 0, winreg.KEY_READ) as key:
            value, _ = winreg.QueryValueEx(key, "")
        if value != ASSOC_PROGID:
            return False
    except (FileNotFoundError, OSError):
        return False

    try:
        with winreg.OpenKey(
            root, f"{_PROGID_KEY}\\shell\\open\\command", 0, winreg.KEY_READ
        ) as key:
            winreg.QueryValueEx(key, "")
        return True
    except (FileNotFoundError, OSError):
        return False
