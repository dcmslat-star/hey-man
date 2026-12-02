"""Tell which screen a frame shows, to queue the next match automatically.

Only three screens matter outside a battle: the lobby (tap Battle), and the
results screen (tap Play Again, or OK if there's no rematch). Everything
else is UNKNOWN and we wait through it.

Buttons are found by the colour of their face inside small fixed boxes,
which survives the arena, event and background behind them. The boxes are
in the bot's canonical 368x652 space; the values were measured on live
frames (a results OK button is ~72% blue in its box, the lobby Battle
button ~67% gold, while the other screen scores under 10%).
"""
from __future__ import annotations

import cv2
import numpy as np

from .screen_consts import SCREENSHOT_WIDTH

# Where each button's coloured face sits, in canonical screenshot pixels:
# (left, top, right, bottom).
LOBBY_BATTLE_BOX = (125, 488, 220, 548)
RESULTS_OK_BOX = (150, 552, 218, 600)
RESULTS_PLAY_AGAIN_BOX = (70, 548, 180, 612)

BATTLE = "battle"
LOBBY = "lobby"
END = "end"
REWARD = "reward"
PARTY = "party"
SEARCHING = "searching"
MODES = "modes"
UNKNOWN = "unknown"

# The 2v2 modal: two gold buttons side by side ("Play with Friend" and
# "Quick Match"), measured on a live 368x652 canonical frame. The taps use
# the buttons' centres, so these boxes must match the button faces exactly:
# just below them is the modal's backdrop, where a tap closes the popup.
PARTY_PLAY_BOX = (40, 330, 178, 382)
PARTY_QUICK_BOX = (192, 330, 330, 382)
PARTY_CLOSE_POINT = (325, 191)
# Lobby is a single Battle tap for 1v1. For 2v2 the same tap opens the 2v2
# modal, whose Quick Match button joins the queue. The shield right of the
# Battle button opens Game Modes, which is not part of the queue flow.
LOBBY_PARTY_POINT = (301, 530)

# "Searching for opponent..." has a large red Cancel button; tapping the
# arena behind it would be pointless, so auto-queue must wait it out.
SEARCH_BOX = (127, 462, 240, 516)

# Top-centre strip where a reward/card screen shows its stars.
STAR_BOX = (140, 55, 228, 140)


def _crop(shot: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    h, w = shot.shape[:2]
    x0, y0 = max(0, x0), max(0, y0)
    x1, y1 = min(w, x1), min(h, y1)
    return shot[y0:y1, x0:x1]


def _fractions(shot: np.ndarray, box: tuple[int, int, int, int]) -> tuple[float, float]:
    crop = _crop(shot, box)
    if crop.size == 0:
        return 0.0, 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    blue = ((h >= 88) & (h <= 122) & (s >= 110) & (v >= 120))
    gold = ((h >= 12) & (h <= 42) & (s >= 120) & (v >= 120))
    return float(blue.mean()), float(gold.mean())


def _green_frac(shot: np.ndarray, box: tuple[int, int, int, int]) -> float:
    crop = _crop(shot, box)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    green = ((h >= 45) & (h <= 85) & (s >= 90) & (v >= 90))
    return float(green.mean())


def lobby_action(shot: np.ndarray) -> str | None:
    """What the lobby's main button does: "battle", "join", or nothing.

    A green face is a Join button (a paid or free event entry); the bot
    never taps those, so an auto-queue can't spend gems.
    """
    if shot is None:
        return None
    if _green_frac(shot, LOBBY_BATTLE_BOX) > 0.35:
        return "join"
    _, gold = _fractions(shot, LOBBY_BATTLE_BOX)
    if gold > 0.45:
        return "battle"
    return None


def classify(shot: np.ndarray) -> str:
    """The screen this canonical frame shows, or UNKNOWN."""
    if shot is None:
        return UNKNOWN
    # The mode picker is a distinctive full-screen sheet: recognise it first
    # so no lobby or result tap is made while it is covering the screen.
    if is_modes_sheet(shot):
        return MODES
    ok_blue, _ = _fractions(shot, RESULTS_OK_BOX)
    _, again_gold = _fractions(shot, RESULTS_PLAY_AGAIN_BOX)
    if ok_blue > 0.40 or again_gold > 0.50:
        return END
    # The 2v2 modal has two gold buttons side by side.
    _, play_gold = _fractions(shot, PARTY_PLAY_BOX)
    _, quick_gold = _fractions(shot, PARTY_QUICK_BOX)
    if play_gold > 0.35 and quick_gold > 0.35:
        return PARTY
    if _search_red(shot) > 0.35:
        return SEARCHING
    action = lobby_action(shot)
    if action is not None and ok_blue < 0.30:
        return LOBBY
    if _star_frac(shot) > 0.03:
        return REWARD
    return UNKNOWN


def _search_red(shot: np.ndarray) -> float:
    """Red pixels in the Cancel button: the matchmaking screen."""
    crop = _crop(shot, SEARCH_BOX)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    red = ((h <= 6) | (h >= 170)) & (s >= 120) & (v >= 110)
    return float(red.mean())


def _star_frac(shot: np.ndarray) -> float:
    """Gold pixels in the star strip: a reward or card-unlock screen."""
    crop = _crop(shot, STAR_BOX)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    gold = ((h >= 15) & (h <= 40) & (s >= 140) & (v >= 170))
    return float(gold.mean())


def reward_tap_point() -> tuple[int, int]:
    """Tap anywhere on a reward/chest/card screen to dismiss or open it."""
    return (184, 340)


def end_tap_point(shot: np.ndarray, allow_rematch: bool = True) -> tuple[int, int]:
    """Where to tap on the results screen.

    A rematch button re-queues the mode the match was played in, which would
    skip the mode the auto-queue just picked, so callers that go on to choose
    a mode pass ``allow_rematch=False`` and take the plain OK button instead.
    """
    if allow_rematch:
        _, again_gold = _fractions(shot, RESULTS_PLAY_AGAIN_BOX)
        if again_gold > 0.50:
            return _centre(RESULTS_PLAY_AGAIN_BOX)
    return _centre(RESULTS_OK_BOX)


def lobby_battle_point(shot: np.ndarray | None = None) -> tuple[int, int]:
    """The Battle button, found on the frame when one is supplied.

    The lobby scrolls a little between sessions, so a fixed centre is not
    reliable; the button's gold face is big and unmistakable.
    """
    if shot is not None:
        found = _largest_gold(shot)
        if found is not None:
            return found
    return _centre(LOBBY_BATTLE_BOX)


def lobby_mode_point(shot: np.ndarray | None = None) -> tuple[int, int]:
    """The mode crest to the right of Battle."""
    x, y = lobby_battle_point(shot)
    return (min(SCREENSHOT_WIDTH - 14, x + 112), y)


def lobby_event_point(shot: np.ndarray | None = None) -> tuple[int, int]:
    """The Event card above Battle."""
    x, y = lobby_battle_point(shot)
    return (x, max(40, y - 78))


def _largest_gold(shot: np.ndarray) -> tuple[int, int] | None:
    h, w = shot.shape[:2]
    y0, y1 = int(h * 0.62), int(h * 0.93)
    x0, x1 = int(w * 0.24), int(w * 0.76)
    crop = shot[y0:y1, x0:x1]
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    hh, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    mask = (((hh >= 12) & (hh <= 42) & (s >= 120) & (v >= 120)).astype(np.uint8)) * 255
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best = None
    best_area = 0.0
    for contour in contours:
        area = cv2.contourArea(contour)
        if area < 900:
            continue
        bx, by, bw, bh = cv2.boundingRect(contour)
        if bw < 45 or bh < 18:
            continue
        if area > best_area:
            best_area = area
            best = (x0 + bx + bw // 2, y0 + by + bh // 2)
    return best


def lobby_party_point() -> tuple[int, int]:
    """The lobby's 2v2 button, right of Battle (opens Game Modes)."""
    return LOBBY_PARTY_POINT


def party_quick_match_point() -> tuple[int, int]:
    """Quick Match in the 2v2 modal."""
    return _centre(PARTY_QUICK_BOX)


def party_close_point() -> tuple[int, int]:
    """The 2v2 modal's X, used to back out when the wrong mode is selected."""
    return PARTY_CLOSE_POINT


# --- Game Modes sheet -------------------------------------------------
# The mode crest right of Battle opens Game Modes. The sheet opens scrolled to
# the top every time, rows move around as events come and go, and every row
# carries a static icon on its right. So a mode is found by matching that icon
# instead of by tapping a remembered row position. All values are canonical
# 368x652 pixels, measured on a live sheet.
MODES_CHEVRON_BOX = (152, 78, 216, 114)   # close tab at the top
MODES_TITLE_BOX = (60, 122, 310, 158)     # the "Game Modes" title band
MODES_CLOSE_POINT = (184, 95)
MODES_ICON_LEFT = 214                     # icons live right of this column
MODES_ICON_SCORE = 0.80
MODES_SHEET_ICON_SCORE = 0.80
# The row tap has to stay clear of the Battle button underneath: if the sheet
# closed a moment early, a tap at the Battle button's x would queue a match.
MODES_TAP_X = 70
MODES_TAP_MIN_Y = 190                     # below the fixed title band
MODES_TAP_MAX_Y = 600                     # above the hand / bottom edge
MODES_SCROLL_POINT = (184, 552)
MODES_SCROLL_TO = (184, 356)
MODES_SCROLL_STEPS = 7
MODE_ORDER = ("trophy", "ranked", "1v1", "2v2")


def _white_fraction(shot: np.ndarray, box: tuple[int, int, int, int],
                    min_value: int = 230, max_sat: int = 40) -> float:
    """Share of the box that is (near) white, like the sheet's lettering."""
    crop = _crop(shot, box)
    if crop.size == 0:
        return 0.0
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[:, :, 2] > min_value) & (hsv[:, :, 1] < max_sat)
    return float(mask.mean())


def is_modes_sheet(shot: np.ndarray) -> bool:
    """The Game Modes sheet: its white title bar and at least one mode row.

    "Game Modes" is white lettering on a band across the top of the sheet in
    every theme the game ships (blue band, lavender band); the lobby's top bar
    there is gold or dark artwork, never white text. Requiring a known row
    icon as well means the arena or a popup can never be mistaken for it.
    """
    if shot is None:
        return False
    if _white_fraction(shot, MODES_TITLE_BOX) <= 0.10:
        return False
    for mode in MODE_ORDER:
        match = mode_icon_match(shot, mode)
        if match is not None and match[2] >= MODES_SHEET_ICON_SCORE:
            return True
    return False


def mode_icon_match(shot: np.ndarray, mode: str) -> tuple[int, int, float] | None:
    """The best match of a mode's row icon: (centre_x, centre_y, score)."""
    if shot is None:
        return None
    from . import mode_icons

    template = mode_icons.icon(mode)
    if template is None:
        return None
    th, tw = template.shape[:2]
    if shot.shape[0] < th or shot.shape[1] < tw:
        return None
    result = cv2.matchTemplate(shot, template, cv2.TM_CCOEFF_NORMED)
    # Only the icon column counts, so one mode's artwork cannot score on
    # another row's card.
    half = tw // 2
    cut = max(0, MODES_ICON_LEFT - half)
    if cut:
        result[:, :cut] = -1.0
    _, score, _, loc = cv2.minMaxLoc(result)
    return (loc[0] + half, loc[1] + th // 2, float(score))


def modes_row_point(shot: np.ndarray, mode: str) -> tuple[int, int] | None:
    """Where to tap that mode's row, or None when it is not tappable now."""
    match = mode_icon_match(shot, mode)
    if match is None:
        return None
    _, y, score = match
    if score < MODES_ICON_SCORE:
        return None
    if y < MODES_TAP_MIN_Y or y > MODES_TAP_MAX_Y:
        return None
    return (MODES_TAP_X, int(y))


def mode_rows(shot: np.ndarray) -> dict[str, tuple[int, int]]:
    """Every mode whose row can be tapped in this frame."""
    rows: dict[str, tuple[int, int]] = {}
    if shot is None:
        return rows
    for mode in MODE_ORDER:
        point = modes_row_point(shot, mode)
        if point is not None:
            rows[mode] = point
    return rows


def lobby_crest(shot: np.ndarray, size: int = 18) -> np.ndarray | None:
    """The selected mode's icon from the blue tab right of Battle.

    It is the only reliable way to know which mode the game is set to
    without opening the mode sheet, which is what makes "already in 1v1,
    just press Battle" possible.
    """
    if shot is None:
        return None
    bx, by = lobby_battle_point(shot)
    crop = _crop(shot, (bx + 70, by - 38, bx + 160, by + 40))
    if crop.size == 0:
        return None
    h, w = crop.shape[:2]
    # Skip the notification badge in the top-right corner and the yellow
    # pointer at the bottom: they change independently of the mode.
    inner = crop[int(h * 0.18):int(h * 0.80), int(w * 0.14):int(w * 0.86)]
    if inner.size == 0:
        return None
    return cv2.resize(inner, (size, size), interpolation=cv2.INTER_AREA)


def crest_matches(patch: np.ndarray | None, reference: np.ndarray | None,
                  limit: float = 18.0) -> bool:
    """Whether two crest patches show the same mode icon."""
    if patch is None or reference is None:
        return False
    if patch.shape != reference.shape:
        return False
    diff = np.abs(patch.astype(np.int16) - reference.astype(np.int16))
    return float(diff.mean()) <= limit


def modes_has_row(shot: np.ndarray, mode: str) -> bool:
    """Whether that mode's row is anywhere on the sheet (even under the bar)."""
    match = mode_icon_match(shot, mode)
    return match is not None and match[2] >= MODES_ICON_SCORE


def modes_needs_scroll(mode: str) -> bool:
    """Every row except Trophy Road can sit below the fold."""
    return mode != "trophy"


# --- Battle Log / reporting ------------------------------------------
# Top-right hamburger, then the first row of that menu ("Battle Log").
MENU_POINT = (340, 63)
BATTLE_LOG_POINT = (218, 40)
# The blue round "i" on the newest battle entry opens the battle details,
# where the opponent's profile (and its report action) is reachable.
BATTLE_LOG_INFO_POINT = (330, 157)
# The newest entry's result label: red "DEFEAT", gold "VICTORY".
BATTLE_LOG_RESULT_BOX = (14, 122, 105, 156)
# The log sometimes opens already scrolled, with the newest entry's header
# near the top instead of below the title bar.
BATTLE_LOG_RESULT_BOX_TOP = (14, 55, 105, 92)
BATTLE_LOG_SCROLL_POINT = (184, 250)
BATTLE_LOG_SCROLL_TO = (184, 460)


def is_defeat(shot: np.ndarray) -> bool:
    """Whether the newest battle log entry says DEFEAT.

    The label sits on the grey header: defeat is drawn in red, victory in
    gold, so the red fraction is a reliable, cheap discriminator. The log
    can open at two scroll positions, so both header regions are checked.
    """
    if shot is None:
        return False
    for box in (BATTLE_LOG_RESULT_BOX, BATTLE_LOG_RESULT_BOX_TOP):
        crop = _crop(shot, box)
        if crop.size == 0:
            continue
        hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
        h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
        red = ((h <= 8) | (h >= 172)) & (s >= 110) & (v >= 90)
        if float(red.mean()) > 0.10:
            return True
    return False


# Reporting follows Supercell's own route: battle log -> the opponent's
# profile -> the cogwheel under their name -> Report -> reason -> submit.
REPORT_PROFILE_POINT = (240, 196)   # opponent banner on the battle details
REPORT_GEAR_POINT = (184, 312)      # cogwheel beneath the player name
REPORT_MENU_POINT = (184, 352)      # "Report" in the cogwheel menu
REPORT_REASON_POINT = (184, 300)    # first reason in the dropdown
REPORT_CONFIRM_POINT = (184, 470)   # submit button
REPORT_REASON_ORDER = ("Inappropriate Name", "Inappropriate Clan Name", "Other")


def report_reason_point(reason: str) -> tuple[int, int]:
    """The row of the configured reason in the report dropdown."""
    try:
        index = REPORT_REASON_ORDER.index(str(reason))
    except ValueError:
        index = 0
    return (REPORT_REASON_POINT[0], REPORT_REASON_POINT[1] + 44 * index)






def _centre(box: tuple[int, int, int, int]) -> tuple[int, int]:
    x0, y0, x1, y1 = box
    return ((x0 + x1) // 2, (y0 + y1) // 2)
