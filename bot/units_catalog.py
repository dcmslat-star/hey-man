"""Unit ids in the tile model's channel order."""
from __future__ import annotations

DETECTOR_UNITS: list[str] = [
    "archer", "archer_queen", "balloon", "bandit", "barbarian", "barbarian_hut",
    "bat", "battle_healer", "battle_ram", "bomb_tower", "bomber", "bowler",
    "brawler", "cannon", "cannon_cart", "dark_prince", "dart_goblin",
    "electro_dragon", "electro_giant", "electro_spirit", "electro_wizard",
    "elite_barbarian", "elixir_collector", "elixir_golem_large",
    "elixir_golem_medium", "elixir_golem_small", "executioner", "fire_spirit",
    "firecracker", "fisherman", "flying_machine", "furnace", "giant",
    "giant_skeleton", "giant_snowball", "goblin", "goblin_cage", "goblin_drill",
    "goblin_hut", "golden_knight", "golem", "golemite", "guard", "heal_spirit",
    "hog", "hog_rider", "baby_dragon", "hunter", "ice_golem", "ice_spirit",
    "ice_wizard", "inferno_dragon", "inferno_tower", "knight", "lava_hound",
    "lava_pup", "little_prince", "lumberjack", "magic_archer", "mega_knight",
    "mega_minion", "mighty_miner", "miner", "minion", "minipekka", "monk",
    "mortar", "mother_witch", "musketeer", "night_witch", "pekka",
    "phoenix_egg", "phoenix_large", "phoenix_small", "prince", "princess",
    "ram_rider", "rascal_boy", "rascal_girl", "royal_ghost", "royal_giant",
    "royal_guardian", "royal_hog", "royal_recruit", "skeleton",
    "skeleton_dragon", "skeleton_king", "sparky", "spear_goblin", "tesla",
    "tombstone", "valkyrie", "wall_breaker", "witch", "wizard", "x_bow",
    "zappy", "berserker", "boss_bandit", "goblin_demolisher", "goblin_giant",
    "goblin_machine", "goblinstein", "goblinstein_doctor", "rune_giant",
    "skeleton_barrel", "spirit_empress", "spirit_empress_mounted",
    "suspicious_bush", "bomb",
]

FLYERS = frozenset({
    "archer", "balloon", "bat", "baby_dragon", "electro_dragon",
    "flying_machine", "inferno_dragon", "lava_hound", "lava_pup",
    "mega_minion", "minion", "phoenix_egg", "phoenix_large", "phoenix_small",
    "skeleton_dragon", "hunter",
})

# Tiny troops are only a few pixels wide, so the tile model rates them well
# below a tank. They get their own, lower presence threshold or they'd never
# clear the general one (this is why spirits and skeletons went undetected).
SMALL_UNITS = frozenset({
    "skeleton", "bat", "minion", "mega_minion", "goblin", "spear_goblin",
    "bomber", "dart_goblin", "fire_spirit", "ice_spirit", "heal_spirit",
    "electro_spirit", "spirit_empress", "wall_breaker", "lava_pup",
    "golemite", "elixir_golem_small", "elixir_golem_medium",
    "phoenix_small", "phoenix_egg", "princess", "rascal_boy", "rascal_girl",
    "suspicious_bush", "bomb", "skeleton_barrel", "guard", "giant_snowball",
})

CAN_LAND_ON_TOWERS = frozenset({"bomb", "phoenix_egg"})

# Units that jump the river (JumpEnabled in the game's logic files), so they
# can legitimately be seen over the water mid-jump.
JUMPS_RIVER = frozenset({
    "dark_prince", "hog", "hog_rider", "prince", "ram_rider", "royal_hog",
})
