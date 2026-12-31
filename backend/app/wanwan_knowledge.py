from __future__ import annotations

"""
Lightweight local knowledge base for Wanwan (Mobile Legends: Bang Bang) POV editing.
Compiled from Liquipedia MLBB Wiki and Mobile Legends Fandom Wiki.
Used offline during local video analysis — no external API calls required.
"""

from typing import Any, Dict, List

# Fight boundary and consolidation rules
PRE_COMBAT_BUFFER_SEC: float = 5.0
POST_COMBAT_BUFFER_SEC: float = 5.0
MERGE_GAP_SEC: float = 10.0

WANWAN_KNOWLEDGE: Dict[str, Any] = {
    "hero": {
        "name": "Wanwan",
        "title": "The Agile Tiger",
        "role": "Marksman",
        "lane": "Gold Lane",
        "pov_assumed": True,
    },
    "abilities": {
        "passive": {
            "name": "Tiger Pace",
            "mechanics": (
                "Reveals enemy Hero Weaknesses and position when hit by Wanwan's weapons. "
                "Hitting Weaknesses deals True Damage and increases damage when all Weaknesses are hit (+40%). "
                "Allows Wanwan to perform a short directional jump/dash after each Basic Attack (Sleeve Dart) or skill cast."
            ),
            "visual_cues": [
                "rapid_directional_jumps",
                "weakness_arc_markers",
                "dart_projectiles",
            ],
        },
        "skill_1": {
            "name": "Swallow's Path",
            "mechanics": (
                "Throws a Fire Swallow in the target direction (triggers Tiger Pace), "
                "turns into 3 rotating Swallow Daggers that return to Wanwan, slowing by 30% for 1.5s "
                "and immobilizing for 0.5s if hit twice."
            ),
            "visual_cues": ["warm_swallow_projectile", "returning_dagger_trails"],
        },
        "skill_2": {
            "name": "Needles in Flowers",
            "mechanics": (
                "Immediately removes all crowd control (CC) from Wanwan, triggers Tiger Pace, "
                "and fires deadly needles at nearby enemies."
            ),
            "visual_cues": ["radial_burst_cleanse", "short_flash_spike"],
        },
        "ultimate": {
            "name": "Crossbow of Tang",
            "mechanics": (
                "Unlocked for 6s after hitting all Weaknesses on an enemy hero (castable on any target). "
                "Wanwan leaps into the air (untargetable, speed boost) and fires rapid arrows. "
                "Killing an enemy hero switches target, extends duration, and boosts attack speed (up to 3x)."
            ),
            "visual_cues": ["airborne_rapid_volley", "sustained_gold_cyan_fx"],
        },
    },
    "banners": {
        # Strictly visual notification banner patterns (OCR + portrait verification, never audio alone)
        "first_blood_phrases": [
            "first blood",
            "firstblood",
            "1st blood",
        ],
        "player_ownership_phrases": [
            "you have slain",
            "you slain",
            "wanwan",
        ],
        "enemy_ownership_phrases": [
            "enemy double kill",
            "enemy triple kill",
            "enemy maniac",
            "enemy savage",
            "enemy killing spree",
            "enemy unstoppable",
            "enemy godlike",
            "enemy legendary",
            "enemy has slain",
            "you have been slain",
            "an ally has been slain",
        ],
        "personal_kill_phrases": [
            "you have slain",
            "double kill",
            "doublekill",
            "triple kill",
            "triplekill",
            "maniac",
            "savage",
            "killing spree",
            "mega kill",
            "unstoppable",
            "monster kill",
            "godlike",
            "legendary",
            "shutdown",
            "shut down",
            "wiped out",
            "wipeout",
        ],
        "ally_kill_phrases": [
            "an ally has slain",
            "ally has slain",
        ],
        "objective_turtle_phrases": [
            "slain the turtle",
            "turtle slain",
            "the turtle",
        ],
        "objective_lord_phrases": [
            "slain the lord",
            "lord slain",
            "the lord",
        ],
        "banner_duration_estimate_sec": 3.5,
    },
    "objectives": {
        "turtle": {
            "first_spawn_sec": 120,
            "respawn_interval_sec": 120,
            "converts_to_lord_sec": 480,
            "include_only_if_wanwan_participates": True,
        },
        "lord": {
            "spawn_after_last_turtle_sec": 120,
            "include_only_if_wanwan_participates": True,
        },
    },
    "exclusions": [
        "roaming",
        "ordinary_creep_farming",
        "minion_wave_clearing_without_enemy_hero",
        "unrelated_fights_without_wanwan",
        "ally_or_enemy_first_blood",
    ],
}


def get_wanwan_knowledge() -> Dict[str, Any]:
    """Return the local Wanwan knowledge dictionary."""
    return WANWAN_KNOWLEDGE


def get_all_banner_phrases() -> List[str]:
    b = WANWAN_KNOWLEDGE["banners"]
    return (
        b["first_blood_phrases"]
        + b["personal_kill_phrases"]
        + b["ally_kill_phrases"]
        + b["objective_turtle_phrases"]
        + b["objective_lord_phrases"]
    )
