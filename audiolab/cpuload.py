"""CPU busy-work for the coil-whine and fan experiments.

While on, a helper process runs single-threaded matrix maths on every logical core, drawing about the most
power the CPU can: that makes coils whine and fans spin up. It runs through pythonw (no console window) at
below-normal priority, so the app and the PC stay responsive. It takes one command per line on stdin ("1"
busy, "0" idle, "p normal" / "p below_normal" its priority), says "ready <its pid>" once it can switch on,
and exits when stdin closes, so it never outlives the app. A venv's pythonw is a launcher that starts the
real interpreter as its child, so the helper sets its own priority and reports its own pid.
"""

from __future__ import annotations

import os
import subprocess
import sys
import threading
from pathlib import Path

BELOW_NORMAL_PRIORITY_CLASS = 0x00004000
NORMAL_PRIORITY_CLASS = 0x00000020
PRIORITIES = {"below_normal": BELOW_NORMAL_PRIORITY_CLASS, "normal": NORMAL_PRIORITY_CLASS}
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def _python() -> str:
    exe = Path(sys.executable)
    windowless = exe.with_name("pythonw.exe")
    return str(windowless if windowless.exists() else exe)


class CpuLoad:
    def __init__(self, priority: str = "below_normal"):
        """`priority`: "below_normal" (default: the app and the PC stay smooth) or "normal" (loads harder)."""
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        self.priority = priority
        self._proc: subprocess.Popen | None = None
        self._ready = threading.Event()
        self.busy = False
        self.pid: int | None = None             # the helper's own process (not the venv launcher's), once ready

    def _start(self) -> None:
        if self._proc is not None:
            if self._proc.poll() is None:
                return
            self.shutdown()                     # it died: close its pipes before starting another
        self._ready.clear()
        self.pid = None
        flags = NO_WINDOW | PRIORITIES[self.priority] if os.name == "nt" else 0
        one_thread = {k: "1" for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")}
        self._proc = subprocess.Popen([_python(), "-m", "audiolab.cpuload"], stdin=subprocess.PIPE,
                                      stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True, bufsize=1,
                                      creationflags=flags, env={**os.environ, **one_thread})
        threading.Thread(target=self._watch, args=(self._proc,), daemon=True).start()

    def _watch(self, proc: subprocess.Popen) -> None:
        with proc.stdout:
            for line in proc.stdout:
                word, _, pid = line.strip().partition(" ")
                if word == "ready" and proc is self._proc:      # not a line from an earlier helper
                    self.pid = int(pid) if pid.isdigit() else proc.pid
                    self._ready.set()

    def prepare(self, timeout: float = 20.0) -> None:
        """Start the helper (idle) and wait until it can switch on instantly."""
        self._start()
        if not self._ready.wait(timeout):
            raise RuntimeError("Couldn't start the CPU load helper.")

    def warm(self) -> None:
        """Start the helper (idle) without waiting, so it can switch on at once later."""
        self._start()

    def set_busy(self, busy: bool) -> None:
        if busy:
            self._start()
        if self._proc is None:
            self.busy = False
            return
        try:
            self._proc.stdin.write("1\n" if busy else "0\n")
            self._proc.stdin.flush()
        except OSError:                         # the helper is gone: close its pipes
            self.shutdown()
            busy = False
        self.busy = busy

    def shutdown(self) -> None:
        if self._proc is None:
            return
        try:
            self._proc.stdin.close()
        except OSError:
            pass
        try:
            self._proc.wait(3)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc, self.busy, self.pid = None, False, None

    def set_priority(self, priority: str) -> None:
        """Switch between "below_normal" and "normal"; a helper that is already running switches at once."""
        if priority not in PRIORITIES:
            raise ValueError(f"priority must be one of {', '.join(PRIORITIES)}")
        self.priority = priority
        if self._proc is None or self._proc.poll() is not None:
            return
        try:                                    # the helper switches itself (see the module doc)
            self._proc.stdin.write(f"p {priority}\n")
            self._proc.stdin.flush()
        except OSError:
            pass


def _set_own_priority(priority: str) -> None:
    if os.name != "nt" or priority not in PRIORITIES:
        return
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetPriorityClass.argtypes = [wintypes.HANDLE, wintypes.DWORD]
    k32.SetPriorityClass(k32.GetCurrentProcess(), PRIORITIES[priority])


def _no_power_throttling() -> None:
    """Windows slows a windowless below-normal process down to its efficient cores ("power throttling"),
    which leaves about half the CPU idle. Opt out: the low priority still lets everything else go first."""
    if os.name != "nt":
        return
    import ctypes
    from ctypes import wintypes

    class State(ctypes.Structure):
        _fields_ = [("Version", wintypes.ULONG), ("ControlMask", wintypes.ULONG), ("StateMask", wintypes.ULONG)]

    k32 = ctypes.windll.kernel32
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.SetProcessInformation.argtypes = [wintypes.HANDLE, ctypes.c_int, ctypes.c_void_p, wintypes.DWORD]
    state = State(1, 1, 0)                      # execution speed: managed by us, never throttled
    k32.SetProcessInformation(k32.GetCurrentProcess(), 4, ctypes.byref(state), ctypes.sizeof(state))


def _serve() -> None:
    import numpy as np

    _no_power_throttling()

    on, stop = threading.Event(), threading.Event()

    def commands() -> None:
        for line in sys.stdin:
            cmd = line.strip()
            if cmd.startswith("p "):
                _set_own_priority(cmd[2:])
            else:
                (on.set if cmd == "1" else on.clear)()
        stop.set()
        on.set()

    threading.Thread(target=commands, daemon=True).start()

    def work(seed: int) -> None:
        # 384 x 384 multiplies (about 1.5 ms each) fit in a core's own cache: full power draw without
        # crowding the memory the app draws with, and long enough to stay off the interpreter lock
        a = np.random.default_rng(seed).random((384, 384), dtype=np.float32)
        b = a.T.copy()
        c = np.empty_like(a)
        while not stop.is_set():
            if on.is_set():
                np.matmul(a, b, out=c)
            else:
                on.wait(0.25)

    workers = [threading.Thread(target=work, args=(i,), daemon=True) for i in range(os.cpu_count() or 1)]
    for w in workers:
        w.start()
    print("ready", os.getpid(), flush=True)
    stop.wait()


if __name__ == "__main__":
    _serve()
