"""Start the Audio Lab window (optionally opening recordings passed on the command line)."""

from __future__ import annotations

import importlib
import os
import sys
import threading
from pathlib import Path


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if os.name == "nt":
        import ctypes
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("AudioLab.AudioLab")
    # Importing sounddevice starts PortAudio, which asks every sound driver for its devices in C without Python's
    # lock; the window's slowest import, pyqtgraph (creates no Qt objects), loads on another thread meanwhile.
    loading = threading.Thread(target=importlib.import_module, args=("pyqtgraph",), name="import pyqtgraph",
                               daemon=True)
    loading.start()
    import sounddevice  # noqa: F401
    loading.join()
    from PySide6.QtWidgets import QApplication

    from . import theme
    from .live_window import LiveWindow

    app = QApplication.instance() or QApplication([sys.argv[0]])
    app.setApplicationName("Audio Lab")
    theme.apply(app)
    app.setWindowIcon(theme.app_icon())
    win = LiveWindow()
    win.show()
    for arg in argv:
        if Path(arg).is_file():
            win.open_recording(arg)
    return app.exec()
