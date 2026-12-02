"""Welcome animation drawn in a click-through window over the emulator.

This is a plain Win32 layered window on the Windows desktop: it reads no game
memory, touches no game files and sends nothing to Android, so a game update
cannot break it. It is shown once when a bot session starts (and from the
"Play now" button) and disappears by itself after a few seconds.
"""
from __future__ import annotations

import ctypes
import io
import math
import threading
import time
import wave
from ctypes import wintypes

try:  # numpy is a hard dependency of the vision code, but never crash the app
    import numpy as np
except Exception:  # noqa: BLE001
    np = None

user32 = ctypes.WinDLL("user32", use_last_error=True)
gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)

# --- Win32 types -----------------------------------------------------------

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(
    LRESULT, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM
)
WNDENUMPROC = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)


class WNDCLASSEXW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wintypes.UINT),
        ("style", wintypes.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wintypes.HINSTANCE),
        ("hIcon", wintypes.HICON),
        ("hCursor", wintypes.HANDLE),
        ("hbrBackground", wintypes.HBRUSH),
        ("lpszMenuName", wintypes.LPCWSTR),
        ("lpszClassName", wintypes.LPCWSTR),
        ("hIconSm", wintypes.HICON),
    ]


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [("bmiHeader", BITMAPINFOHEADER), ("bmiColors", wintypes.DWORD * 3)]


class BLENDFUNCTION(ctypes.Structure):
    _fields_ = [
        ("BlendOp", ctypes.c_ubyte),
        ("BlendFlags", ctypes.c_ubyte),
        ("SourceConstantAlpha", ctypes.c_ubyte),
        ("AlphaFormat", ctypes.c_ubyte),
    ]


class MSG(ctypes.Structure):
    _fields_ = [
        ("hwnd", wintypes.HWND),
        ("message", wintypes.UINT),
        ("wParam", wintypes.WPARAM),
        ("lParam", wintypes.LPARAM),
        ("time", wintypes.DWORD),
        ("pt", wintypes.POINT),
    ]


class RECT(ctypes.Structure):
    _fields_ = [
        ("left", wintypes.LONG),
        ("top", wintypes.LONG),
        ("right", wintypes.LONG),
        ("bottom", wintypes.LONG),
    ]


user32.CreateWindowExW.restype = wintypes.HWND
user32.CreateWindowExW.argtypes = [
    wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.HWND, wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID,
]
user32.RegisterClassExW.argtypes = [ctypes.POINTER(WNDCLASSEXW)]
user32.EnumWindows.argtypes = [WNDENUMPROC, wintypes.LPARAM]
user32.DefWindowProcW.restype = LRESULT
user32.DefWindowProcW.argtypes = [
    wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
]
user32.GetDC.restype = wintypes.HDC
user32.GetDC.argtypes = [wintypes.HWND]
user32.ReleaseDC.argtypes = [wintypes.HWND, wintypes.HDC]
user32.DestroyWindow.argtypes = [wintypes.HWND]
user32.PeekMessageW.argtypes = [
    ctypes.POINTER(MSG), wintypes.HWND, wintypes.UINT, wintypes.UINT,
    wintypes.UINT,
]
user32.TranslateMessage.argtypes = [ctypes.POINTER(MSG)]
user32.DispatchMessageW.argtypes = [ctypes.POINTER(MSG)]
user32.DispatchMessageW.restype = LRESULT
user32.DrawTextW.argtypes = [
    wintypes.HDC, wintypes.LPCWSTR, ctypes.c_int,
    ctypes.POINTER(RECT), wintypes.UINT,
]
user32.DrawTextW.restype = ctypes.c_int
user32.UpdateLayeredWindow.argtypes = [
    wintypes.HWND, wintypes.HDC, ctypes.POINTER(wintypes.POINT),
    ctypes.POINTER(wintypes.SIZE), wintypes.HDC, ctypes.POINTER(wintypes.POINT),
    wintypes.DWORD, ctypes.POINTER(BLENDFUNCTION), wintypes.DWORD,
]
user32.UpdateLayeredWindow.restype = wintypes.BOOL
gdi32.CreateCompatibleDC.restype = wintypes.HDC
gdi32.CreateCompatibleDC.argtypes = [wintypes.HDC]
gdi32.CreateDIBSection.restype = wintypes.HBITMAP
gdi32.CreateDIBSection.argtypes = [
    wintypes.HDC, ctypes.POINTER(BITMAPINFO), wintypes.UINT,
    ctypes.POINTER(ctypes.c_void_p), wintypes.HANDLE, wintypes.DWORD,
]
gdi32.CreateFontW.restype = wintypes.HFONT
gdi32.CreateFontW.argtypes = [
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.DWORD, wintypes.DWORD, wintypes.DWORD, wintypes.DWORD,
    wintypes.LPCWSTR,
]
gdi32.SelectObject.restype = wintypes.HGDIOBJ
gdi32.SelectObject.argtypes = [wintypes.HDC, wintypes.HGDIOBJ]
gdi32.DeleteObject.argtypes = [wintypes.HGDIOBJ]
gdi32.DeleteDC.argtypes = [wintypes.HDC]
gdi32.SetBkMode.argtypes = [wintypes.HDC, ctypes.c_int]
gdi32.SetTextColor.argtypes = [wintypes.HDC, wintypes.DWORD]
kernel32.GetModuleHandleW.restype = wintypes.HMODULE

WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_TOPMOST = 0x00000008
WS_EX_TOOLWINDOW = 0x00000080
WS_EX_NOACTIVATE = 0x08000000
WS_POPUP = 0x80000000
WS_VISIBLE = 0x10000000
SW_SHOWNOACTIVATE = 4
HWND_TOPMOST = wintypes.HWND(-1)
SWP_NOMOVE = 0x0002
SWP_NOSIZE = 0x0001
SWP_NOACTIVATE = 0x0010
ULW_ALPHA = 0x00000002
AC_SRC_OVER = 0
AC_SRC_ALPHA = 1
DT_CENTER = 0x0001
DT_TOP = 0x0000
DT_VCENTER = 0x0004
DT_SINGLELINE = 0x0020
DT_WORDBREAK = 0x0010
TRANSPARENT = 1
DIB_RGB_COLORS = 0
PM_REMOVE = 0x0001
SM_CXSCREEN = 0
SM_CYSCREEN = 1

CLASS_NAME = "SVJWelcomeOverlay"
TITLE = "WELCOME TO SVJ"
SUBTITLE = "MADE BY SVJ"

_lock = threading.Lock()
_showing = False
# Set by dismiss() to cut an animation short (used when the session stops, so
# the welcome never lingers over the lobby).
_dismiss = threading.Event()
_sound_lock = threading.Lock()
_sound_bytes: bytes | None = None


def _emulator_rect() -> tuple[int, int, int, int]:
    """The visible MuMu display window, or a centred box when it is missing."""
    try:
        found: list[tuple[int, int, int, int]] = []

        @WNDENUMPROC
        def _cb(hwnd, _lp):
            if user32.IsWindowVisible(hwnd) and not user32.IsIconic(hwnd):
                length = user32.GetWindowTextLengthW(hwnd)
                if length:
                    buf = ctypes.create_unicode_buffer(length + 1)
                    user32.GetWindowTextW(hwnd, buf, length + 1)
                    title = buf.value.lower()
                    if "mumu" in title or "android device" in title:
                        rect = RECT()
                        if user32.GetWindowRect(hwnd, ctypes.byref(rect)):
                            w = rect.right - rect.left
                            h = rect.bottom - rect.top
                            if w > 240 and h > 240:
                                found.append((rect.left, rect.top, w, h))
            return True

        user32.EnumWindows(_cb, 0)
        if found:
            # MuMu 12 keeps a landscape launcher window and a tall "Android
            # Device" render window. The render window is the one on screen,
            # so prefer a portrait window before falling back to the largest.
            portrait = [r for r in found if r[3] > r[2]]
            pool = portrait or found
            return max(pool, key=lambda r: r[2] * r[3])
    except Exception:  # noqa: BLE001
        pass

    width = user32.GetSystemMetrics(SM_CXSCREEN) or 1280
    height = user32.GetSystemMetrics(SM_CYSCREEN) or 720
    w, h = int(width * 0.62), int(height * 0.55)
    return (width - w) // 2, (height - h) // 2, w, h


def _splash_rect() -> tuple[int, int, int, int]:
    """A centred splash box on the primary screen.

    The welcome used to sit over the MuMu launcher window, which put the title
    off to one side. A screen-centred box keeps it in the middle no matter
    where the emulator or the app window happens to be.
    """
    screen_w = user32.GetSystemMetrics(SM_CXSCREEN) or 1280
    screen_h = user32.GetSystemMetrics(SM_CYSCREEN) or 720
    width = min(screen_w, int(min(max(screen_w * 0.40, 700), 960)))
    height = min(screen_h, int(min(max(screen_h * 0.56, 560), 720)))
    return (screen_w - width) // 2, (screen_h - height) // 2, width, height


def _ease_out(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return 1.0 - (1.0 - value) ** 3


def _chime_wav() -> bytes:
    """A short rising gold chime, synthesised so the exe ships no audio file."""
    sample_rate = 44100
    duration = 1.9
    n = int(sample_rate * duration)
    t = np.arange(n, dtype=np.float32) / sample_rate
    out = np.zeros(n, dtype=np.float32)
    notes = (
        (523.25, 0.00, 1.10),   # C5
        (659.25, 0.09, 1.05),   # E5
        (783.99, 0.18, 1.00),   # G5
        (987.77, 0.27, 0.95),   # B5
        (1046.50, 0.38, 1.42),  # C6, held
    )
    for freq, start, length in notes:
        i0 = int(start * sample_rate)
        i1 = min(n, int((start + length) * sample_rate))
        tt = t[i0:i1] - start
        attack = 1.0 - np.exp(-70.0 * tt)
        env = attack * np.exp(-3.0 * tt)
        tone = (
            np.sin(2 * np.pi * freq * tt)
            + 0.28 * np.sin(2 * np.pi * freq * 2 * tt)
            + 0.10 * np.sin(2 * np.pi * freq * 3 * tt)
        )
        out[i0:i1] += (env * tone).astype(np.float32) * 0.20
    # warm low swell under the sparkle
    swell = (
        np.sin(2 * np.pi * 130.81 * t)
        * np.minimum(1.0, t / 0.25)
        * np.exp(-1.2 * t)
        * 0.10
    )
    out += swell.astype(np.float32)
    tail = int(0.25 * sample_rate)
    out[-tail:] *= np.linspace(1.0, 0.0, tail, dtype=np.float32)
    out = np.tanh(out * 1.1)
    pcm = np.clip(out * 0.85 * 32767, -32768, 32767).astype(np.int16)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(pcm.tobytes())
    return buffer.getvalue()


def _play_sound() -> None:
    """Play the welcome chime asynchronously through Windows' own mixer."""
    global _sound_bytes
    if np is None:
        return
    try:
        import winsound

        with _sound_lock:
            if _sound_bytes is None:
                _sound_bytes = _chime_wav()
        # winsound refuses SND_ASYNC with SND_MEMORY ("Cannot play
        # asynchronously from memory"), which is why the chime used to be
        # silent. Play it synchronously - this already runs on its own thread,
        # and dismiss() can still cut it short with PlaySound(None, 0).
        winsound.PlaySound(
            _sound_bytes,
            winsound.SND_MEMORY | winsound.SND_NODEFAULT,
        )
    except Exception:  # noqa: BLE001
        pass


def _stop_sound() -> None:
    try:
        import winsound

        winsound.PlaySound(None, 0)
    except Exception:  # noqa: BLE001
        pass


def dismiss() -> None:
    """Cut the animation and its sound short (called when the bot stops)."""
    _dismiss.set()
    _stop_sound()


def _box_blur(values, radius: int):
    """Separable box blur using cumulative sums (no scipy needed)."""
    radius = max(1, int(radius))
    size = 2 * radius + 1
    for axis in (0, 1):
        pad = ([(radius + 1, radius), (0, 0)] if axis == 0
               else [(0, 0), (radius + 1, radius)])
        padded = np.pad(values, pad, mode="edge")
        cum = np.cumsum(padded, axis=axis, dtype=np.float32)
        if axis == 0:
            values = (cum[size:, :] - cum[:-size, :]) / size
        else:
            values = (cum[:, size:] - cum[:, :-size]) / size
    return values


def _run(text: str, subtitle: str, seconds: float) -> None:
    if np is None:
        return
    hinst = kernel32.GetModuleHandleW(None)
    wndproc = WNDPROC(lambda hwnd, msg, wp, lp: user32.DefWindowProcW(hwnd, msg, wp, lp))
    wc = WNDCLASSEXW()
    wc.cbSize = ctypes.sizeof(WNDCLASSEXW)
    wc.lpfnWndProc = wndproc
    wc.hInstance = hinst
    wc.lpszClassName = CLASS_NAME
    try:
        user32.RegisterClassExW(ctypes.byref(wc))
    except Exception:  # noqa: BLE001
        pass

    x, y, width, height = _splash_rect()
    ex_style = (
        WS_EX_LAYERED | WS_EX_TRANSPARENT | WS_EX_TOPMOST
        | WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE
    )
    hwnd = user32.CreateWindowExW(
        ex_style, CLASS_NAME, "SVJ", WS_POPUP | WS_VISIBLE,
        x, y, width, height, None, None, hinst, None,
    )
    if not hwnd:
        return

    screen_dc = user32.GetDC(None)
    mem_dc = gdi32.CreateCompatibleDC(screen_dc)
    bmi = BITMAPINFO()
    bmi.bmiHeader.biSize = ctypes.sizeof(BITMAPINFOHEADER)
    bmi.bmiHeader.biWidth = width
    bmi.bmiHeader.biHeight = -height          # top-down rows
    bmi.bmiHeader.biPlanes = 1
    bmi.bmiHeader.biBitCount = 32
    bmi.bmiHeader.biCompression = 0
    bits = ctypes.c_void_p()
    bitmap = gdi32.CreateDIBSection(
        screen_dc, ctypes.byref(bmi), DIB_RGB_COLORS, ctypes.byref(bits), None, 0
    )
    old_bitmap = gdi32.SelectObject(mem_dc, bitmap)

    main_px = max(20, min(int(height * 0.115), int(width * 0.085)))
    sub_px = max(10, int(main_px * 0.30))
    keep_font = gdi32.CreateFontW(
        12, 0, 0, 0, 400, 0, 0, 0, 1, 0, 0, 4, 0, "Segoe UI"
    )
    old_font = gdi32.SelectObject(mem_dc, keep_font)
    gdi32.SetBkMode(mem_dc, TRANSPARENT)
    gdi32.SetTextColor(mem_dc, 0x00FFFFFF)

    # Gradient runs over the title band rather than the whole window so the
    # metallic gold stays visible instead of washing out.
    band_top = height * 0.5 - main_px * 0.66
    band_bottom = height * 0.5 + main_px * 0.66
    rows = np.clip(
        (np.arange(height, dtype=np.float32)[:, None] - band_top)
        / max(1.0, band_bottom - band_top),
        0.0,
        1.0,
    )
    top_bgr = np.array([210, 240, 255], dtype=np.float32)     # warm white-gold
    mid_bgr = np.array([118, 198, 236], dtype=np.float32)     # rich gold
    low_bgr = np.array([48, 128, 180], dtype=np.float32)      # deep bronze
    colour_rows = np.where(
        rows < 0.5,
        top_bgr + (mid_bgr - top_bgr) * (rows / 0.5),
        mid_bgr + (low_bgr - mid_bgr) * ((rows - 0.5) / 0.5),
    )  # (height, 3)
    glow_bgr = np.array([38, 148, 242], dtype=np.float32)     # ember glow
    xs = np.arange(width, dtype=np.float32)[None, :]
    band = max(30.0, width * 0.045)
    gh, gw = max(1, height // 4), max(1, width // 4)

    # Fixed sparkle field around the title (deterministic, so no allocation).
    sparks = [
        ((i * 0.6180339887) % 1.0, (i * 0.379) % 1.0, i * 1.71)
        for i in range(18)
    ]

    buf = (ctypes.c_uint8 * (width * height * 4)).from_address(bits.value)
    frame = np.ctypeslib.as_array(buf).reshape(height, width, 4)

    def pump() -> None:
        msg = MSG()
        while user32.PeekMessageW(ctypes.byref(msg), None, 0, 0, PM_REMOVE):
            user32.TranslateMessage(ctypes.byref(msg))
            user32.DispatchMessageW(ctypes.byref(msg))

    started = time.perf_counter()
    frame_time = 1.0 / 40.0
    next_frame = 0.0
    blend = BLENDFUNCTION(AC_SRC_OVER, 0, 255, AC_SRC_ALPHA)
    size = wintypes.SIZE(width, height)
    dest = wintypes.POINT(x, y)
    source = wintypes.POINT(0, 0)

    try:
        while True:
            now = time.perf_counter()
            t = now - started
            if t >= seconds or _dismiss.is_set():
                break
            if t < next_frame:
                pump()
                time.sleep(min(frame_time, next_frame - t))
                continue
            next_frame = max(next_frame + frame_time, t)

            # -- timeline: pop in with a small overshoot, breathe, fade out.
            grow = min(1.0, t / 0.62)
            scale = 0.70 + 0.38 * _ease_out(grow)
            if t > 0.62:
                settle = min(1.0, (t - 0.62) / 0.36)
                scale = 1.08 - 0.08 * settle
            bob = math.sin((t - 0.5) * 1.9) * 2.2 if t > 0.62 else 0.0
            rise = int(30 * (1.0 - _ease_out(t / 0.55)) + bob)
            fade_in = min(1.0, t / 0.30)
            fade_out = min(1.0, max(0.0, (seconds - t) / 0.85))
            alpha_mul = min(fade_in, fade_out)

            # One bright shine sweep across the title after it lands.
            sweep = (t - 0.55) / 2.1
            if 0.0 <= sweep <= 1.0:
                shine_x = -0.35 * width + sweep * 1.7 * width
                shine = np.exp(-((xs - shine_x) / band) ** 2) * 0.85
            else:
                shine = np.zeros((1, width), dtype=np.float32)

            ctypes.memset(bits, 0, width * height * 4)
            main_rect = RECT(0, rise - 10, width, height)
            frame_main = gdi32.CreateFontW(
                max(12, int(main_px * scale)), 0, 0, 0, 900, 0, 0, 0,
                1, 0, 0, 4, 0, "Segoe UI Black",
            )
            gdi32.SelectObject(mem_dc, frame_main)
            user32.DrawTextW(
                mem_dc, text, -1, ctypes.byref(main_rect),
                DT_CENTER | DT_SINGLELINE | DT_VCENTER,
            )
            spaced = " ".join(subtitle) if subtitle else ""
            sub_rect = RECT(
                0, (rise + height) // 2 + int(main_px * scale * 0.54), width, height,
            )
            frame_sub = gdi32.CreateFontW(
                max(9, int(sub_px * scale)), 0, 0, 0, 700, 0, 0, 0,
                1, 0, 0, 4, 0, "Segoe UI",
            )
            gdi32.SelectObject(mem_dc, frame_sub)
            user32.DrawTextW(
                mem_dc, spaced, -1, ctypes.byref(sub_rect),
                DT_CENTER | DT_SINGLELINE | DT_TOP,
            )
            gdi32.SelectObject(mem_dc, keep_font)
            for f in (frame_main, frame_sub):
                try:
                    gdi32.DeleteObject(f)
                except Exception:  # noqa: BLE001
                    pass

            mask = frame[..., :3].max(axis=2).astype(np.float32) / 255.0
            if float(mask.max()) <= 0.0:
                user32.UpdateLayeredWindow(
                    hwnd, screen_dc, ctypes.byref(dest), ctypes.byref(size),
                    mem_dc, ctypes.byref(source), 0, ctypes.byref(blend), ULW_ALPHA,
                )
                pump()
                continue

            # -- soft glow: blur a quarter-size copy, then stretch it back.
            small = mask[: gh * 4, : gw * 4].reshape(gh, 4, gw, 4).mean(axis=(1, 3))
            glow_small = _box_blur(_box_blur(small, 4), 3)
            glow = np.zeros((height, width), dtype=np.float32)
            up = np.repeat(np.repeat(glow_small, 4, axis=0), 4, axis=1)
            glow[: up.shape[0], : up.shape[1]] = up
            glow = np.clip(glow * 3.4, 0.0, 1.0)
            glow *= 0.80 + 0.20 * math.sin(t * 3.6)

            weight_text = mask[..., None]
            weight_glow = (glow * 0.88)[..., None]
            text_rgb = (
                colour_rows[:, None, :]
                + (255.0 - colour_rows[:, None, :]) * shine[..., None]
            )
            rgb = (
                text_rgb * weight_text + glow_bgr[None, None, :] * weight_glow
            ) / np.maximum(weight_text + weight_glow, 0.02)
            alpha = np.maximum(mask, glow * 0.88)

            # -- twinkles around the title: tiny additive white sparks.
            for u, v, phase in sparks:
                twinkle = math.sin(t * 2.7 + phase) ** 3
                if twinkle <= 0.06:
                    continue
                cx = width * (0.5 + (u - 0.5) * 0.96)
                cy = height * (0.5 + (v - 0.5) * 0.62) + rise * 0.6
                radius = 1.0 + 2.6 * twinkle
                x0 = max(0, int(cx - radius) - 1)
                x1 = min(width, int(cx + radius) + 2)
                y0 = max(0, int(cy - radius) - 1)
                y1 = min(height, int(cy + radius) + 2)
                if x0 >= x1 or y0 >= y1:
                    continue
                yy, xx = np.ogrid[y0:y1, x0:x1]
                dot = np.exp(
                    -((xx - cx) ** 2 + (yy - cy) ** 2) / (radius * radius * 0.9)
                ).astype(np.float32) * min(1.0, twinkle)
                alpha[y0:y1, x0:x1] = np.maximum(alpha[y0:y1, x0:x1], dot)
                rgb[y0:y1, x0:x1] = (
                    rgb[y0:y1, x0:x1] * (1.0 - dot[..., None])
                    + 255.0 * dot[..., None]
                )

            alpha = np.clip(alpha, 0.0, 1.0) * alpha_mul
            frame[..., :3] = np.clip(rgb * alpha[..., None], 0, 255).astype(np.uint8)
            frame[..., 3] = np.clip(alpha * 255.0, 0, 255).astype(np.uint8)
            user32.UpdateLayeredWindow(
                hwnd, screen_dc, ctypes.byref(dest), ctypes.byref(size),
                mem_dc, ctypes.byref(source), 0, ctypes.byref(blend), ULW_ALPHA,
            )
            pump()
    finally:
        gdi32.SelectObject(mem_dc, old_bitmap)
        gdi32.SelectObject(mem_dc, old_font)
        for obj in (keep_font, bitmap):
            try:
                gdi32.DeleteObject(obj)
            except Exception:  # noqa: BLE001
                pass
        gdi32.DeleteDC(mem_dc)
        user32.ReleaseDC(None, screen_dc)
        user32.DestroyWindow(hwnd)


def welcome(
    text: str = TITLE,
    subtitle: str = SUBTITLE,
    seconds: float = 4.6,
    sound: bool = True,
) -> bool:
    """Show the animation on a background thread. Never raises."""
    global _showing
    if np is None:
        return False
    with _lock:
        if _showing:
            return False
        _showing = True
        _dismiss.clear()

    if sound:
        threading.Thread(target=_play_sound, name="svj-chime", daemon=True).start()

    def run() -> None:
        global _showing
        try:
            _run(text, subtitle, seconds)
        except Exception:  # noqa: BLE001
            pass
        finally:
            with _lock:
                _showing = False

    threading.Thread(target=run, name="svj-welcome", daemon=True).start()
    return True
