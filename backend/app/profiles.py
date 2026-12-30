from __future__ import annotations

from typing import Any, Dict, List

HERO_ROSTER: List[str] = [
    "Franco", "Wanwan", "Fanny", "Gusion", "Lancelot", "Ling", "Hayabusa", "Chou",
    "Kagura", "Beatrix", "Brody", "Claude", "Layla", "Miya", "Lesley", "Granger",
    "Karrie", "Moskov", "Bruno", "Melissa", "Irithel", "Clint", "Nathan", "Tigreal",
    "Khufra", "Atlas", "Akai", "Johnson", "Grock", "Minotaur", "Kaja", "Ruby",
    "Minsitthar", "Benedetta", "Joy", "Nolan", "Arlott", "Suyou", "Julian", "Yin",
    "Fredrinn", "Terizla", "Yu Zhong", "Paquito", "Alpha", "Alucard", "Zilong",
    "Saber", "Natalia", "Helcurt", "Karina", "Aamon", "Harith", "Lunox", "Pharsa",
    "Xavier", "Novaria", "Valentina", "Cecilion", "Angela", "Estes", "Floryn",
]

HOOK_HEROES = {"Franco", "Kaja", "Minsitthar", "Ruby", "Atlas"}
ASSASSIN_HEROES = {
    "Fanny", "Gusion", "Lancelot", "Ling", "Hayabusa", "Saber", "Natalia",
    "Helcurt", "Karina", "Aamon", "Nolan", "Joy", "Benedetta", "Yin", "Suyou",
}
MARKSMAN_HEROES = {
    "Wanwan", "Beatrix", "Brody", "Claude", "Layla", "Miya", "Lesley", "Granger",
    "Karrie", "Moskov", "Bruno", "Melissa", "Irithel", "Clint", "Nathan",
}
TANK_HEROES = {
    "Tigreal", "Khufra", "Atlas", "Akai", "Johnson", "Grock", "Minotaur",
    "Fredrinn", "Franco",
}

PROFILES: Dict[str, Dict[str, Any]] = {
    "franco": {
        "id": "franco",
        "name": "Franco — Hook & CC",
        "tagline": "Hook trajectory, pull-to-kill chains & instant replay focus",
        "accent": "#29b6d1",
        "pre_roll": 3.5,
        "post_roll": 3.0,
        "slow_mo_factor": 0.6,
        "zoom_factor": 1.24,
        "priority_events": ["multi_hook", "hook_kill", "best_hook", "hook_hit", "wipeout", "first_blood", "comeback"],
        "weights": {"hook": 1.35, "multi_kill": 1.1, "outplay": 1.15, "objective": 1.0, "kill": 1.0},
        "replay_events": ["multi_hook", "hook_kill", "best_hook", "savage", "maniac", "best_outplay"],
        "default_sfx": "hook",
        "pacing": "deliberate",
    },
    "wanwan": {
        "id": "wanwan",
        "name": "Wanwan — Mobility & Savage",
        "tagline": "High-tempo dashes, weakness breaks & explosive multi-kills",
        "accent": "#f0a500",
        "pre_roll": 2.5,
        "post_roll": 3.0,
        "slow_mo_factor": 0.65,
        "zoom_factor": 1.2,
        "priority_events": ["savage", "maniac", "triple_kill", "best_outplay", "low_hp_escape", "double_kill"],
        "weights": {"hook": 0.9, "multi_kill": 1.35, "outplay": 1.25, "objective": 0.95, "kill": 1.1},
        "replay_events": ["savage", "maniac", "best_outplay"],
        "default_sfx": "impact",
        "pacing": "fast",
    },
    "assassin": {
        "id": "assassin",
        "name": "Assassin — Burst & Outplay",
        "tagline": "Fast cuts, burst combos, freeze-frame peaks & clutch escapes",
        "accent": "#e05252",
        "pre_roll": 2.4,
        "post_roll": 2.4,
        "slow_mo_factor": 0.58,
        "zoom_factor": 1.22,
        "priority_events": ["best_outplay", "savage", "maniac", "low_hp_escape", "legendary", "triple_kill", "first_blood"],
        "weights": {"hook": 1.0, "multi_kill": 1.2, "outplay": 1.35, "objective": 0.9, "kill": 1.15},
        "replay_events": ["savage", "best_outplay", "maniac"],
        "default_sfx": "whoosh",
        "pacing": "snappy",
    },
    "marksman": {
        "id": "marksman",
        "name": "Marksman — Positioning & Multi-Kill",
        "tagline": "Late-game DPS carries, Lord secures & clean team-fight sweeps",
        "accent": "#f0a500",
        "pre_roll": 3.0,
        "post_roll": 3.2,
        "slow_mo_factor": 0.68,
        "zoom_factor": 1.16,
        "priority_events": ["savage", "maniac", "wipeout", "triple_kill", "legendary", "lord_fight", "tower_destroy"],
        "weights": {"hook": 0.95, "multi_kill": 1.3, "outplay": 1.1, "objective": 1.15, "kill": 1.05},
        "replay_events": ["savage", "maniac", "wipeout"],
        "default_sfx": "bass",
        "pacing": "balanced",
    },
    "tank": {
        "id": "tank",
        "name": "Tank — Teamfight & Initiation",
        "tagline": "Big sets, base defence, Turtle/Lord contests & game-winning calls",
        "accent": "#2ebd85",
        "pre_roll": 3.8,
        "post_roll": 3.5,
        "slow_mo_factor": 0.7,
        "zoom_factor": 1.15,
        "priority_events": ["wipeout", "base_defence", "comeback", "lord_fight", "turtle_fight", "multi_hook", "hook_kill"],
        "weights": {"hook": 1.2, "multi_kill": 1.05, "outplay": 1.1, "objective": 1.35, "kill": 0.95},
        "replay_events": ["wipeout", "multi_hook", "comeback", "base_defence"],
        "default_sfx": "bass",
        "pacing": "cinematic",
    },
}


def suggest_profile(hero_name: str | None, event_types: List[str] | None = None) -> str:
    if hero_name:
        h = hero_name.strip().title()
        if h == "Franco" or h in HOOK_HEROES:
            return "franco"
        if h == "Wanwan":
            return "wanwan"
        if h in ASSASSIN_HEROES:
            return "assassin"
        if h in MARKSMAN_HEROES:
            return "marksman"
        if h in TANK_HEROES:
            return "tank"

    if event_types:
        et = set(event_types)
        if any("hook" in e for e in et):
            return "franco"
        if "savage" in et and ("best_outplay" in et or "low_hp_escape" in et):
            return "wanwan"
        if "base_defence" in et or "lord_fight" in et:
            return "tank"
        if "best_outplay" in et and "first_blood" in et:
            return "assassin"

    return "marksman"


def resolve_profile(profile_key: str, hero_name: str | None = None, event_types: List[str] | None = None) -> Dict[str, Any]:
    if not profile_key or profile_key == "auto":
        profile_key = suggest_profile(hero_name, event_types)
    return PROFILES.get(profile_key, PROFILES["marksman"])
