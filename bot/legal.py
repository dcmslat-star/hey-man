"""Legal placement tiles.

18 wide, 32 tall, (0,0) bottom-left. Own half is y < 15. The river blocks
ground units on rows 15-16 except at the bridges, unless the card jumps it.
Standing towers block ground units and buildings; flyers pass over.
"""
from __future__ import annotations

ROWS = 32
COLS = 18
RIVER_ROWS = (15, 16)
BRIDGE_COLS = frozenset({2, 3, 4, 13, 14, 15})
JUMPS_RIVER = frozenset({
    "dark_prince", "hog_rider", "hog", "prince", "ram_rider", "royal_hogs", "bandit",
})
FLYERS = frozenset({
    "archer", "balloon", "bat", "bats", "baby_dragon", "electro_dragon",
    "flying_machine", "inferno_dragon", "lava_hound", "lava_pup", "mega_minion",
    "minion", "minion_horde", "minions", "skeleton_dragon", "skeleton_dragons",
    "phoenix", "phoenix_egg", "hunter",
})
TOWER_TILES = {
    "left_enemy_princess": (2, 24, 4, 26),
    "right_enemy_princess": (13, 24, 15, 26),
    "left_ally_princess": (2, 5, 4, 7),
    "right_ally_princess": (13, 5, 15, 7),
    "enemy_king": (7, 27, 10, 30),
    "ally_king": (7, 1, 10, 4),
}


def _blocked_tiles(tower_hp: dict[str, float]) -> set[tuple[int, int]]:
    out: set[tuple[int, int]] = set()
    for name, (x0, y0, x1, y1) in TOWER_TILES.items():
        if tower_hp.get(name, -1) == 0:
            continue
        for x in range(x0, x1 + 1):
            for y in range(y0, y1 + 1):
                out.add((x, y))
    return out


def legal_tiles(
    card_name: str,
    card_type: str,
    tower_hp: dict[str, float],
    left_open: bool,
    right_open: bool,
) -> list[tuple[int, int]]:
    """Every tile the card may be dropped on right now."""
    is_spell = card_type == "spell"
    is_building = card_type == "building"
    is_flyer = card_name in FLYERS
    jumps = card_name in JUMPS_RIVER
    blocked = _blocked_tiles(tower_hp)

    if is_spell:
        return [(x, y) for y in range(ROWS) for x in range(COLS)]

    out: list[tuple[int, int]] = []
    for y in range(ROWS):
        own_half = y < 15
        for x in range(COLS):
            if own_half:
                allowed = True
            elif is_building:
                allowed = False
            else:
                allowed = left_open if x_lane(x) == "left" else right_open
            if not allowed:
                continue
            if (x, y) in blocked:
                continue
            if y in RIVER_ROWS and not is_flyer and not jumps and x not in BRIDGE_COLS:
                continue
            out.append((x, y))
    return out


def x_lane(x: int) -> str:
    return "left" if x < COLS // 2 else "right"
