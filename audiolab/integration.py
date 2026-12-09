"""Wire Audio Lab into Windows and AI agents: shortcuts with the app icon, and MCP configs for this
folder (.omp/mcp.json for OMP, .mcp.json for Claude Code and other MCP clients).

Run `audiolab setup` again after moving the folder: both hold absolute paths.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .paths import PROJECT

ICON = PROJECT / "audiolab" / "assets" / "audiolab.ico"
MCP_CONFIGS = (PROJECT / ".omp" / "mcp.json", PROJECT / ".mcp.json")
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _python(windowless: bool) -> Path:
    exe = Path(sys.executable)
    candidate = exe.with_name("pythonw.exe" if windowless else "python.exe")
    return candidate if candidate.exists() else exe


def mcp_entry() -> dict:
    # recordings and the zebra experiment can run for minutes; clients default to ~30 s per request
    return {"type": "stdio", "command": str(_python(windowless=False)), "args": ["-m", "audiolab", "mcp"],
            "cwd": str(PROJECT), "timeout": 1_200_000}


def write_mcp_configs() -> list[str]:
    """Add (or refresh) the "audiolab" server in each config, keeping any other servers."""
    written = []
    for path in MCP_CONFIGS:
        data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        data.setdefault("mcpServers", {})["audiolab"] = mcp_entry()
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
        written.append(str(path))
    return written


def _ps_quote(value: str | Path) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def make_shortcuts(folders: list[Path]) -> list[str]:
    """'Audio Lab.lnk' in each folder: opens the app without a console window."""
    if os.name != "nt":
        return []
    from . import theme
    from .lab import qt_app
    qt_app(offscreen=True)
    theme.write_ico(ICON)
    made = []
    for folder in folders:
        folder.mkdir(parents=True, exist_ok=True)
        link = folder / "Audio Lab.lnk"
        script = (f"$s = (New-Object -ComObject WScript.Shell).CreateShortcut({_ps_quote(link)}); "
                  f"$s.TargetPath = {_ps_quote(_python(windowless=True))}; $s.Arguments = '-m audiolab'; "
                  f"$s.WorkingDirectory = {_ps_quote(PROJECT)}; $s.IconLocation = {_ps_quote(f'{ICON},0')}; "
                  "$s.Description = 'Audio Lab: live spectrogram and spectrum experiments'; $s.Save()")
        subprocess.run(["powershell.exe", "-NoProfile", "-NonInteractive", "-WindowStyle", "Hidden",
                        "-Command", script], check=True, capture_output=True, stdin=subprocess.DEVNULL,
                       creationflags=NO_WINDOW)
        made.append(str(link))
    return made
