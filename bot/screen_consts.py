"""Boxes and tile geometry in the canonical 368x652 screenshot space.

The published models were trained on 368x652 frames from a 720x1280 device.
This build of the game draws the *arena* about 11% larger and higher than
those training frames, while the HUD (hand, elixir bar) sits exactly where it
did. So HUD boxes use the training coordinates, and arena boxes are pushed
through a small camera transform measured on live battle frames.

Every frame is resized into this space before reading, so these boxes are
always valid regardless of the emulator's resolution.
"""
from __future__ import annotations

import cv2
import numpy as np

SCREENSHOT_WIDTH = 368
SCREENSHOT_HEIGHT = 652

# Cards: the next card, then the four in hand. Measured on live frames from
# this game build: the hand's slots are wider (66 px) and 69 px apart, and
# start at x=81, unlike the older 61 px / 66 px training layout. The narrow
# old box cut a slice off slots 1 and 3, which is why their art kept being
# read as a different card.
NEXT_CARD_BOX = (20, 607, 54, 650)
_CARD_Y = 545
_CARD_INIT_X = 81
_CARD_WIDTH = 66
_CARD_HEIGHT = 76
_CARD_DELTA_X = 69

CARD_BOXES: list[tuple[int, int, int, int]] = [
    NEXT_CARD_BOX,
    *(
        (
            _CARD_INIT_X + i * _CARD_DELTA_X,
            _CARD_Y,
            _CARD_INIT_X + i * _CARD_DELTA_X + _CARD_WIDTH,
            _CARD_Y + _CARD_HEIGHT,
        )
        for i in range(4)
    ),
]

# Tap point for each of the four hand slots, in screenshot pixels.
HAND_TAP_POINTS: list[tuple[int, int]] = [
    (round((b[0] + b[2]) / 2), round((b[1] + b[3]) / 2))
    for b in CARD_BOXES[1:]
]

# Elixir (HUD: unchanged).
ELIXIR_BOX = (100, 630, 360, 641)
ELIXIR_NUMBER_BOX = (100, 618, 132, 646)

# Battle timer: the "Time left:" label moved up with the camera.
TIMER_BOX = (304, 31, 368, 68)

# The arena camera, measured against live frames: a point in the training
# layout maps to CAMERA_SCALE * point + offset here. Only the arena is
# transformed; the HUD is not.
CAMERA_SCALE = 1.11
CAMERA_OFFSET_X = -20.0
CAMERA_OFFSET_Y = -55.0


def camera_point(x: float, y: float) -> tuple[float, float]:
    return (
        CAMERA_SCALE * x + CAMERA_OFFSET_X,
        CAMERA_SCALE * y + CAMERA_OFFSET_Y,
    )


def camera_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
    x0, y0, x1, y1 = box
    ax, ay = camera_point(x0, y0)
    bx, by = camera_point(x1, y1)
    return (round(ax), round(ay), round(bx), round(by))


# Training boxes, then the same boxes on this build's camera.
_TRAINING_PRINCESS_BOXES = {
    "left_enemy_princess": (65, 104, 129, 136),
    "right_enemy_princess": (245, 104, 309, 136),
    "left_ally_princess": (65, 400, 129, 432),
    "right_ally_princess": (245, 400, 309, 432),
}
_TRAINING_KING_BOXES = {
    "enemy_king": (147, 37, 221, 69),
    "ally_king": (147, 488, 221, 520),
}

# Training boxes, then the same boxes on this build's camera. The enemy
# princess numbers sit lower than the camera-transformed training box
# predicted (the digits were half cut off), so they're measured directly on
# live frames. The enemy king number only appears once its tower is damaged
# and is drawn just under the crown, so its box is below the level badge to
# avoid reading "11" as HP.
PRINCESS_TOWER_BOXES = {
    # Re-measured after the December 2025 client update, which moved the
    # enemy towers (and their HP numbers) up and out a little; the old boxes
    # then read nothing at all in a 1v1.
    "left_enemy_princess": (66, 64, 106, 92),
    "right_enemy_princess": (259, 64, 299, 92),
    "left_ally_princess": (74, 398, 126, 422),
    "right_ally_princess": (244, 398, 296, 422),
}

# The same 1v1 camera before the December 2025 client update. Kept as its own
# layout so either client reads: the reader scores every layout and keeps the
# one that actually finds numbers, so an update that moves the towers only
# needs a new measured set here, not a rewrite.
PRINCESS_TOWER_BOXES_PREV = {
    "left_enemy_princess": (74, 99, 128, 123),
    "right_enemy_princess": (244, 100, 296, 124),
    "left_ally_princess": (74, 398, 126, 422),
    "right_ally_princess": (244, 398, 296, 422),
}

# The camera is different in 1v1 (the whole arena fits) and 2v2 (zoomed in).
# A tight digit crop is required - the model is position-sensitive - so keep
# one measured set per layout and let TowerHPReader pick whichever reads.
PRINCESS_TOWER_BOXES_ALT = {
    "left_enemy_princess": (64, 84, 106, 106),
    "right_enemy_princess": (255, 95, 295, 117),
    # Ally princesses sit under the HUD in this layout; leave them unknown
    # (the tile mask treats unknown as alive, which is the safe default).
    "left_ally_princess": (0, 0, 1, 1),
    "right_ally_princess": (0, 0, 1, 1),
}
KING_TOWER_BOXES = {
    "enemy_king": (172, 31, 208, 51),
    "ally_king": (166, 471, 205, 494),
}
TOWER_BOXES = {**PRINCESS_TOWER_BOXES, **KING_TOWER_BOXES}
# The reader tries each layout and keeps the one that actually reads numbers.
TOWER_LAYOUTS = [
    TOWER_BOXES,
    {**PRINCESS_TOWER_BOXES_ALT, **KING_TOWER_BOXES},
    {**PRINCESS_TOWER_BOXES_PREV, **KING_TOWER_BOXES},
]


def _expand(box: tuple[int, int, int, int], dx: int = 28, dy: int = 22):
    x0, y0, x1, y1 = box
    return (
        max(0, x0 - dx), max(0, y0 - dy),
        min(SCREENSHOT_WIDTH, x1 + dx), min(SCREENSHOT_HEIGHT, y1 + dy),
    )


# Generous search areas for the automatic digit locator (used only when a
# tight box misses). A camera can sit a few pixels off between matches, so
# rather than hard-code another set of tight boxes the reader finds the white
# HP text inside these areas.
TOWER_AUTO_REGIONS = [
    {key: _expand(box) for key, box in layout.items()}
    for layout in TOWER_LAYOUTS
]
# The 1v1 full-arena camera draws the enemy tower numbers much higher
# (about y=55-80) and smaller than the 2v2 camera. The search area has to
# reach up to the HP bar, and stops before the top-right timer (x>=304) so
# "1:59" can never be read as tower health.
TOWER_AUTO_REGIONS[0] = {
    "left_enemy_princess": (30, 40, 175, 150),
    "right_enemy_princess": (195, 40, 302, 150),
    "left_ally_princess": (30, 330, 170, 520),
    "right_ally_princess": (198, 330, 340, 520),
    "enemy_king": (120, 8, 250, 120),
    "ally_king": (118, 420, 252, 575),
}
# The full-arena camera hides the ally towers outside their placeholder
# boxes, so this layout uses measured regions instead of expansions.
TOWER_AUTO_REGIONS[1] = {
    "left_enemy_princess": (35, 42, 165, 140),
    "right_enemy_princess": (205, 42, 302, 140),
    "left_ally_princess": (35, 325, 168, 500),
    "right_ally_princess": (198, 325, 340, 500),
    "enemy_king": (120, 8, 250, 105),
    "ally_king": (120, 430, 250, 545),
}

# Arena tiles: (0,0) is the bottom-left tile, 18 wide x 32 tall.
TILE_HEIGHT = 26.23
TILE_WIDTH = 32.56
N_HEIGHT_TILES = 15
N_WIDE_TILES = 18
ROWS = 32
COLS = 18
# The reference tile constants are in device (720x1280) pixels.
DISPLAY_WIDTH = 720
DISPLAY_HEIGHT = 1280
TILE_INIT_X = 65.5
TILE_INIT_Y = 284.9

TOWER_TILES = {
    "left_enemy_princess": (2, 24, 4, 26),
    "right_enemy_princess": (13, 24, 15, 26),
    "left_ally_princess": (2, 5, 4, 7),
    "right_ally_princess": (13, 5, 15, 7),
    "enemy_king": (7, 27, 10, 30),
    "ally_king": (7, 1, 10, 4),
}

# The arena field, in the training frame's coordinates: (8, 33, 360, 513)
# is the 352x480 crop the unit model was trained on. Checked on live battle
# frames: this exact crop finds real troops at 0.3-0.6 confidence, while a
# camera-transformed/padded crop smeared them below threshold.
UNIT_VIEW_BOX = (8, 33, 360, 513)


def unit_view(img: np.ndarray) -> np.ndarray:
    """The arena crop the unit model expects."""
    x0, y0, x1, y1 = UNIT_VIEW_BOX
    return img[y0:y1, x0:x1]


def crop_box(img: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = img.shape[:2]
    return img[max(0, y0):min(h, y1), max(0, x0):min(w, x1)]


def to_canonical(frame: np.ndarray) -> np.ndarray:
    """Map a capture into the model's 368x652 space.

    Scales by width so the HUD keeps its proportions, then anchors to the
    bottom (where the elixir bar and hand live) and pads or crops vertically.
    """
    h, w = frame.shape[:2]
    if w == SCREENSHOT_WIDTH and h == SCREENSHOT_HEIGHT:
        return frame
    scale = SCREENSHOT_WIDTH / max(1, w)
    new_h = max(1, round(h * scale))
    resized = cv2.resize(frame, (SCREENSHOT_WIDTH, new_h), interpolation=cv2.INTER_AREA)
    if new_h == SCREENSHOT_HEIGHT:
        return resized
    canvas = np.zeros((SCREENSHOT_HEIGHT, SCREENSHOT_WIDTH, 3), np.uint8)
    if new_h > SCREENSHOT_HEIGHT:
        canvas[:] = resized[new_h - SCREENSHOT_HEIGHT:, :]
    else:
        canvas[SCREENSHOT_HEIGHT - new_h:, :] = resized
    return canvas


def tile_to_screenshot(tile_x: float, tile_y: float) -> tuple[int, int]:
    """Centre of a tile, in this build's canonical screenshot pixels.

    First the training-space formula (the published constants are in device
    pixels), then the measured camera transform.
    """
    x = (TILE_INIT_X + (tile_x + 0.5) * TILE_WIDTH) * (
        SCREENSHOT_WIDTH / DISPLAY_WIDTH
    )
    y = (
        DISPLAY_HEIGHT - TILE_INIT_Y - (tile_y + 0.5) * TILE_HEIGHT
    ) * (SCREENSHOT_HEIGHT / DISPLAY_HEIGHT)
    cx, cy = camera_point(x, y)
    return int(round(cx)), int(round(cy))


def screenshot_to_device(x: float, y: float, device_size: tuple[int, int]) -> tuple[int, int]:
    dw, dh = device_size
    return (
        int(round(x * dw / SCREENSHOT_WIDTH)),
        int(round(y * dh / SCREENSHOT_HEIGHT)),
    )
