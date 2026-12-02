"""Runtime protection for the release build.

No local check is unbeatable: a determined attacker with the binary can patch
anything that runs on their own machine. What this file does is remove the
easy routes and fail closed:

* refuses to run under a debugger or a known instrumentation tool
* refuses to run from loose source (only the frozen release build is valid)
* is re-checked while the bot runs, so attaching later also stops it

The licence itself is still enforced by KeyAuth on every command and
revalidated on a timer; this is defence in depth, not a replacement.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys

# Debuggers, instrumentation and TLS interceptors. Wireshark is deliberately
# absent: it is passive and far too common to treat as an attack.
_SUSPECT = {
    "x64dbg.exe", "x32dbg.exe", "ollydbg.exe", "ida.exe", "ida64.exe",
    "idag.exe", "idag64.exe", "dnspy.exe", "dnspy-x86.exe",
    "cheatengine-x86_64.exe", "cheatengine-i386.exe", "cheatengine.exe",
    "processhacker.exe", "systeminformer.exe", "frida-server.exe",
    "frida-helper-32.exe", "frida-helper-64.exe", "mitmproxy.exe",
    "mitmdump.exe", "mitmweb.exe", "charles.exe", "http-toolkit.exe",
    "ghidra.exe", "pestudio.exe", "lordpe.exe", "scylla.exe", "x96dbg.exe",
}

_CREATE_NO_WINDOW = 0x08000000


def _debugger_attached() -> bool:
    if sys.gettrace() is not None:
        return True
    if sys.platform != "win32":
        return False
    try:
        kernel32 = ctypes.windll.kernel32
        if kernel32.IsDebuggerPresent():
            return True
        present = ctypes.c_int(0)
        current = kernel32.GetCurrentProcess()
        if kernel32.CheckRemoteDebuggerPresent(current, ctypes.byref(present)):
            return bool(present.value)
    except Exception:  # noqa: BLE001
        pass
    return False


def _suspect_process() -> str | None:
    if sys.platform != "win32":
        return None
    try:
        out = subprocess.run(
            ["tasklist", "/FO", "CSV", "/NH"],
            capture_output=True, text=True, timeout=6,
            creationflags=_CREATE_NO_WINDOW,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    for line in (out.stdout or "").splitlines():
        name = line.split('","')[0].strip('"').strip().lower()
        if name in _SUSPECT:
            return name
    return None


def check() -> str | None:
    """A human-readable reason the build must stop, or None when clean."""
    if os.environ.get("PHANTOM_DEV") == "1":
        return None
    if not getattr(sys, "frozen", False):
        return (
            "This copy is not the protected release build.\n\n"
            "Run the installed CR BOT executable, not the source files."
        )
    if _debugger_attached():
        return "A debugger is attached. Close it and launch CR BOT again."
    tool = _suspect_process()
    if tool:
        return (
            f"{tool} is running. Close all debugging and interception tools "
            "before launching CR BOT."
        )
    return None


def alert(text: str) -> None:
    try:
        ctypes.windll.user32.MessageBoxW(0, text, "CR BOT", 0x10)
    except Exception:  # noqa: BLE001
        print(f"[guard] {text}", file=sys.stderr)


def enforce() -> None:
    reason = check()
    if reason:
        alert(reason)
        raise SystemExit(2)
