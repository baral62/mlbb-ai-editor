from __future__ import annotations

"""
Temporal fight detection trackers & confidence scoring for MLBB Wanwan POV:
1. KDATracker: Tracks top-right (K, D, A) across consecutive frames with OCR glitch/blur
   filtering and deduplication so the same KDA change is never counted twice.
2. EnemyHPBarTracker: Tracks individual enemy hero red HP bars across consecutive frames,
   handling moving enemies and detecting per-hero HP reduction.
3. compute_fight_confidence: Combines KDA changes, enemy HP reduction, player HP reduction,
   player attack/skill/cooldown evidence, and visual banners into a single 0..1 confidence score.
"""

from typing import Any, Dict, List, Optional, Tuple
import math

FIGHT_CONFIDENCE_THRESHOLD = 0.55


class KDATracker:
    """
    Tracks (Kills, Deaths, Assists) across consecutive frames.
    - Rejects blurry/None OCR frames without losing state.
    - Rejects impossible OCR jumps (decreases or > +2 in a single step).
    - Requires 2 consistent readings (or 1 reading when corroborated by a visual banner)
      before confirming a KDA increment, and never counts the same increment twice.
    """

    def __init__(self) -> None:
        self.confirmed: Optional[Tuple[int, int, int]] = None
        self._pending: Optional[Tuple[int, int, int]] = None
        self._pending_count: int = 0
        self.total_kill_changes: int = 0
        self.total_death_changes: int = 0
        self.total_assist_changes: int = 0

    def update(
        self,
        reading: Optional[Tuple[Optional[int], Optional[int], Optional[int]]],
        corroborated_by_banner: bool = False,
    ) -> Dict[str, Any]:
        out = {
            "confirmed_kda": self.confirmed,
            "kill_confirmed": False,
            "death_confirmed": False,
            "assist_confirmed": False,
            "ocr_rejected": False,
        }
        if reading is None:
            return out

        rk, rd, ra = reading
        # Require at least 2 readable digits for any KDA reading
        if sum(1 for v in (rk, rd, ra) if v is not None) < 2:
            out["ocr_rejected"] = True
            return out
        # Validate any non-null digits
        if (rk is not None and not (0 <= rk <= 60)) or (rd is not None and not (0 <= rd <= 40)) or (ra is not None and not (0 <= ra <= 60)):
            out["ocr_rejected"] = True
            return out

        # Baseline initialization requires all 3 digits to be present (never initialize from partial reading)
        if self.confirmed is None:
            if rk is None or rd is None or ra is None:
                return out
            full_reading = (rk, rd, ra)
            if full_reading == (0, 0, 0) or corroborated_by_banner:
                self.confirmed = full_reading
                self._pending = None
                self._pending_count = 0
                out["confirmed_kda"] = self.confirmed
                return out
            if self._pending == full_reading:
                self._pending_count += 1
                if self._pending_count >= 2:
                    self.confirmed = full_reading
                    self._pending = None
                    self._pending_count = 0
                    out["confirmed_kda"] = self.confirmed
            else:
                self._pending = full_reading
                self._pending_count = 1
            return out

        ck, cd, ca = self.confirmed
        # Carry forward previously confirmed digit ONLY when a slot is None (never increments a None slot)
        k = ck if rk is None else rk
        d = cd if rd is None else rd
        a = ca if ra is None else ra
        resolved = (k, d, a)

        dk, dd, da = k - ck, d - cd, a - ca

        # Reject impossible OCR glitches (decreases or huge single-frame jumps)
        if dk < 0 or dd < 0 or da < 0 or dk > 2 or dd > 1 or da > 2:
            out["ocr_rejected"] = True
            return out

        # No change
        if dk == 0 and dd == 0 and da == 0:
            self._pending = None
            self._pending_count = 0
            return out

        # Confirm change immediately if corroborated by visual banner, else require 2 consecutive frames
        if corroborated_by_banner:
            confirm_now = True
        elif self._pending == resolved:
            self._pending_count += 1
            confirm_now = self._pending_count >= 2
        else:
            self._pending = resolved
            self._pending_count = 1
            confirm_now = False

        if confirm_now:
            self.confirmed = resolved
            self._pending = None
            self._pending_count = 0
            out["confirmed_kda"] = self.confirmed
            if dk > 0 and rk is not None:
                out["kill_confirmed"] = True
                self.total_kill_changes += dk
            if dd > 0 and rd is not None:
                out["death_confirmed"] = True
                self.total_death_changes += dd
            if da > 0 and ra is not None:
                out["assist_confirmed"] = True
                self.total_assist_changes += da

        return out


class EnemyHPBarTracker:
    """
    Temporally tracks individual enemy hero red HP bars across consecutive frames.
    Handles moving enemies via nearest-neighbor centroid matching and detects
    per-hero HP reduction without relying on a single frame.
    """

    def __init__(self, max_match_dist_ratio: float = 0.14) -> None:
        self.max_match_dist_ratio = max_match_dist_ratio
        self._tracks: List[Dict[str, Any]] = []
        self._next_id: int = 1

    def update(
        self,
        bars: List[Tuple[int, int, int, int, int]],
        frame_w: int,
        uncertain_bars: Optional[List[Tuple[int, int, int, int, int]]] = None,
    ) -> Dict[str, Any]:
        """
        Update tracker with current frame's confirmed enemy hero bars: [(x, y, bw, bh, red_px)].
        Optional `uncertain_bars` may bridge at most 1 consecutive occluded frame for an
        already-confirmed hero track, but can NEVER start a new track or promote a 1-frame spike.
        Returns:
        - tracked_enemy_count: number of active tracked enemy heroes
        - persistent_enemy_count: enemies confirmed for >= 2 frames
        - enemy_hp_reduced: True if any tracked enemy hero's red HP pixels dropped significantly
        - max_hp_drop_ratio: largest relative HP drop observed this frame (0..1)
        """
        max_dist = max(40.0, float(frame_w) * self.max_match_dist_ratio)
        used_prev: set[int] = set()
        next_tracks: List[Dict[str, Any]] = []
        enemy_hp_reduced = False
        max_drop_ratio = 0.0

        for (x, y, bw, bh, red_px) in bars:
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            best_idx = -1
            best_d = max_dist

            for idx, tr in enumerate(self._tracks):
                if idx in used_prev:
                    continue
                d = math.hypot(cx - tr["cx"], cy - tr["cy"])
                if d <= best_d:
                    best_d = d
                    best_idx = idx

            if best_idx >= 0:
                used_prev.add(best_idx)
                prev = self._tracks[best_idx]
                prev_px = prev["red_px"]
                # Detect genuine HP reduction on this specific enemy hero
                if prev_px > 0 and (red_px < prev_px * 0.90 or (prev_px - red_px) >= 60):
                    enemy_hp_reduced = True
                    drop = max(0.0, (prev_px - red_px) / float(prev_px))
                    max_drop_ratio = max(max_drop_ratio, round(drop, 3))
                next_tracks.append({
                    "id": prev["id"],
                    "cx": cx,
                    "cy": cy,
                    "bw": bw,
                    "bh": bh,
                    "red_px": red_px,
                    "frames_seen": prev["frames_seen"] + 1,
                    "bridged_frames": 0,
                })
            else:
                tid = self._next_id
                self._next_id += 1
                next_tracks.append({
                    "id": tid,
                    "cx": cx,
                    "cy": cy,
                    "bw": bw,
                    "bh": bh,
                    "red_px": red_px,
                    "frames_seen": 1,
                    "bridged_frames": 0,
                })

        # Safe 1-frame occlusion bridging: if an already-confirmed track was momentarily occluded
        # into `uncertain_bars` at a nearby position, carry the track forward for at most 1 frame
        # WITHOUT incrementing frames_seen (so 1-frame spikes can never become persistent).
        if uncertain_bars:
            used_unc: set[int] = set()
            for idx, tr in enumerate(self._tracks):
                if idx in used_prev or tr.get("bridged_frames", 0) >= 1:
                    continue
                best_u = -1
                best_d = max_dist
                for ui, (ux, uy, ubw, ubh, _) in enumerate(uncertain_bars):
                    if ui in used_unc:
                        continue
                    ucx = ux + ubw / 2.0
                    ucy = uy + ubh / 2.0
                    d = math.hypot(ucx - tr["cx"], ucy - tr["cy"])
                    if d <= best_d:
                        best_d = d
                        best_u = ui
                if best_u >= 0:
                    used_unc.add(best_u)
                    ux, uy, ubw, ubh, ured = uncertain_bars[best_u]
                    next_tracks.append({
                        "id": tr["id"],
                        "cx": ux + ubw / 2.0,
                        "cy": uy + ubh / 2.0,
                        "bw": ubw,
                        "bh": ubh,
                        "red_px": ured,
                        "frames_seen": tr["frames_seen"],  # NOT incremented on uncertain bridge
                        "bridged_frames": 1,
                    })

        self._tracks = next_tracks
        persistent = sum(1 for t in self._tracks if t["frames_seen"] >= 2)
        return {
            "tracked_enemy_count": len(self._tracks),
            "persistent_enemy_count": persistent,
            "enemy_hp_reduced": enemy_hp_reduced,
            "max_hp_drop_ratio": max_drop_ratio,
        }


def compute_fight_confidence(
    *,
    kda_kill: bool = False,
    kda_assist: bool = False,
    kda_death: bool = False,
    verified_banner: bool = False,
    enemy_hero_count: int = 0,
    persistent_enemy_count: int = 0,
    enemy_hp_reduced: bool = False,
    player_hp_reduced: bool = False,
    player_attack_active: bool = False,
    skill_cooldown_changed: bool = False,
    damage_indicator_active: bool = False,
) -> Dict[str, Any]:
    """
    Combine all combat evidence into a 0..1 confidence score.
    - KDA kill/assist/death or verified banner -> strong fight confirmation.
    - Enemy hero HP reduction + player attack/skill/damage -> likely fight (even if nobody dies).
    - Player HP reduction + nearby enemy hero -> possible fight (ambush/failed attack).
    - Nearby enemy hero with NO player participation -> low score (excluded).
    """
    score = 0.0
    reasons: List[str] = []

    if kda_kill or kda_assist or verified_banner:
        score = max(score, 0.90)
        reasons.append("kda_or_banner_kill_assist")
    if kda_death:
        score = max(score, 0.80)
        reasons.append("kda_death")

    player_participating = player_attack_active or skill_cooldown_changed or damage_indicator_active

    if enemy_hero_count >= 1:
        if enemy_hp_reduced and player_participating:
            score = max(score, 0.78)
            reasons.append("enemy_hp_reduced_with_player_attack")
        elif player_hp_reduced:
            score = max(score, 0.68)
            reasons.append("player_damaged_near_enemy_hero")
        elif persistent_enemy_count >= 1 and player_attack_active and (skill_cooldown_changed or damage_indicator_active):
            score = max(score, 0.62)
            reasons.append("sustained_enemy_hero_with_player_skills")
        else:
            # Enemy hero visible, but no player participation -> do not save unrelated fight
            score = max(score, 0.20)
            reasons.append("enemy_hero_without_player_participation")

    is_fight = score >= FIGHT_CONFIDENCE_THRESHOLD
    return {
        "confidence": round(min(1.0, score), 3),
        "is_fight": is_fight,
        "player_participating": player_participating or player_hp_reduced or kda_kill or kda_assist or kda_death,
        "reasons": reasons,
    }


HIGHLIGHT_PRIORITIES = {
    "kill_streak": "highest",
    "team_fight": "highest",
    "enemy_base_siege_team_fight": "highest",
    "enemy_hero_fight": "highest",
    "objective_lord_turtle": "high",
    "enemy_tower_push": "medium",
    "buff_objective": "low",
    "allied_tower": "exclude",
    "allied_base": "exclude",
    "minion_jungle_roaming": "exclude",
}


def classify_highlight_event(
    *,
    is_hero_fight: bool = False,
    kda_kill: bool = False,
    kda_assist: bool = False,
    verified_kill_banner: bool = False,
    enemy_hero_count: int = 0,
    ally_hero_count: int = 0,
    player_participating: bool = False,
    enemy_tower_detected: bool = False,
    allied_tower_detected: bool = False,
    enemy_base_detected: bool = False,
    allied_base_detected: bool = False,
    objective_boss_detected: bool = False,
    verified_objective_banner: bool = False,
    buff_objective_detected: bool = False,
) -> Dict[str, Any]:
    """
    Classify a gameplay frame/window into a structured highlight category and priority:
    - Highest: kill_streak, enemy_base_siege_team_fight, team_fight, enemy_hero_fight
    - High: objective_lord_turtle
    - Medium: enemy_tower_push (ONLY when attacking enemy tower WITHOUT enemy hero combat)
    - Low: buff_objective (Red/Blue buff)
    - Exclude: allied_tower, allied_base, minion_jungle_roaming (or nearby heroes with no combat)
    """
    # 1. Kill events & streaks (Highest Priority)
    if kda_kill or kda_assist or verified_kill_banner:
        if enemy_base_detected and enemy_hero_count >= 1:
            return {
                "category": "enemy_base_siege_team_fight",
                "reference_label": "TEAM_FIGHT + BASE_SIEGE",
                "priority": "highest",
                "include": True,
            }
        if enemy_hero_count >= 2 or (enemy_hero_count >= 1 and ally_hero_count >= 1):
            return {
                "category": "team_fight",
                "reference_label": "KILL_EVENT",
                "priority": "highest",
                "include": True,
            }
        return {
            "category": "kill_streak",
            "reference_label": "KILL_EVENT",
            "priority": "highest",
            "include": True,
        }

    # 2. Enemy hero combat (Highest Priority) — requires actual combat + player participation
    if is_hero_fight and enemy_hero_count >= 1 and player_participating:
        if enemy_base_detected:
            return {
                "category": "enemy_base_siege_team_fight",
                "reference_label": "TEAM_FIGHT + BASE_SIEGE",
                "priority": "highest",
                "include": True,
            }
        if enemy_hero_count >= 2 or ally_hero_count >= 1:
            return {
                "category": "team_fight",
                "reference_label": "TEAM_FIGHT",
                "priority": "highest",
                "include": True,
            }
        if enemy_tower_detected:
            return {
                "category": "enemy_hero_fight",
                "reference_label": "HERO_FIGHT + TOWER_CONTEXT",
                "priority": "highest",
                "include": True,
            }
        return {
            "category": "enemy_hero_fight",
            "reference_label": "ENEMY_HERO_FIGHT",
            "priority": "highest",
            "include": True,
        }

    # 3. Lord / Turtle objective fights (High Priority) — requires player participation
    if (objective_boss_detected or verified_objective_banner) and player_participating:
        return {
            "category": "objective_lord_turtle",
            "reference_label": "OBJECTIVE_LORD_TURTLE",
            "priority": "high",
            "include": True,
        }

    # 4. Enemy tower attack WITHOUT enemy hero combat -> separate Medium Priority objective
    if (enemy_tower_detected or enemy_base_detected) and player_participating and enemy_hero_count == 0:
        return {
            "category": "enemy_tower_push",
            "reference_label": "ENEMY_TOWER_ATTACK",
            "priority": "medium",
            "include": True,
        }

    # 5. Allied tower / allied base without enemy hero combat -> Exclude
    if allied_base_detected:
        return {
            "category": "allied_base",
            "reference_label": "ALLIED_BASE_EXCLUDE",
            "priority": "exclude",
            "include": False,
        }
    if allied_tower_detected:
        return {
            "category": "allied_tower",
            "reference_label": "ALLIED_TOWER_EXCLUDE",
            "priority": "exclude",
            "include": False,
        }

    # 6. Red / Blue buff -> Low Priority
    if buff_objective_detected and player_participating:
        return {
            "category": "buff_objective",
            "reference_label": "BUFF_OBJECTIVE_LOW",
            "priority": "low",
            "include": False,
        }

    # 7. Ordinary minion farming, jungle farming, roaming, or nearby heroes without combat -> Exclude
    return {
        "category": "minion_jungle_roaming",
        "reference_label": "EXCLUDE_NON_COMBAT",
        "priority": "exclude",
        "include": False,
    }


class DeathRespawnTracker:
    """
    Reliable state machine for player Death and Respawn detection:
    - Enters DEAD when `death_overlay_confirmed` ("View Death Replay" + numeric countdown)
      or confirmed `kda_death_inc` is observed.
    - Tracks decreasing countdown values across consecutive samples; stays DEAD while countdown is visible.
    - Countdown disappearance alone NEVER confirms respawn.
    - Respawn requires multi-signal alive confirmation (countdown absent + player hero visible +
      player's own centered HP bar visible + Recall/Regen controls active) across 2 consecutive frames.
    - If confirmation is unreliable, remains DEAD / unconfirmed.
    """

    def __init__(self, confirm_frames: int = 2, countdown_tolerance_sec: float = 2.0) -> None:
        self.state: str = "ALIVE"
        self.confirm_frames = max(2, int(confirm_frames))
        self.countdown_tolerance_sec = float(countdown_tolerance_sec)
        self.death_timestamp: Optional[float] = None
        self.last_countdown: Optional[int] = None
        self.last_countdown_t: Optional[float] = None
        self._alive_streak: int = 0
        self._first_alive_ts: Optional[float] = None
        self.confirmed_intervals: List[Tuple[float, Optional[float]]] = []

    def update(
        self,
        t: float,
        *,
        death_overlay_confirmed: bool = False,
        death_replay_text: bool = False,
        respawn_countdown: Optional[int] = None,
        kda_death_inc: bool = False,
        player_hero_visible: bool = False,
        player_own_hp_bar_visible: bool = False,
        recall_regen_active: bool = False,
    ) -> Dict[str, Any]:
        death_confirmed_now = False
        respawn_confirmed_now = False
        countdown_decreasing = False
        countdown_rejected = False

        if self.state == "ALIVE":
            death_signal = (
                death_overlay_confirmed
                or (death_replay_text and not player_own_hp_bar_visible)
                or kda_death_inc
            )
            if death_signal:
                self.state = "DEAD"
                self.death_timestamp = float(t)
                self.last_countdown = respawn_countdown
                self.last_countdown_t = float(t) if respawn_countdown is not None else None
                self._alive_streak = 0
                self._first_alive_ts = None
                self.confirmed_intervals.append((float(t), None))
                death_confirmed_now = True
        else:
            # Currently DEAD
            if death_overlay_confirmed or death_replay_text or (respawn_countdown is not None and respawn_countdown >= 1):
                # Validate countdown temporally against elapsed time (±2s tolerance);
                # never let a noisy OCR reading overwrite the last valid countdown.
                if respawn_countdown is not None:
                    if self.last_countdown is None or self.last_countdown_t is None:
                        self.last_countdown = respawn_countdown
                        self.last_countdown_t = float(t)
                    else:
                        elapsed = max(0.0, float(t) - self.last_countdown_t)
                        expected = self.last_countdown - elapsed
                        if abs(respawn_countdown - expected) <= self.countdown_tolerance_sec:
                            countdown_decreasing = respawn_countdown < self.last_countdown
                            self.last_countdown = respawn_countdown
                            self.last_countdown_t = float(t)
                        else:
                            countdown_rejected = True
                # Still dead — reset any partial respawn streak
                self._alive_streak = 0
                self._first_alive_ts = None
            else:
                # Countdown is NOT visible — NEVER confirm respawn on disappearance alone!
                # Require ALL multi-signal alive checks across consecutive frames.
                all_alive_signals = (
                    player_hero_visible
                    and player_own_hp_bar_visible
                    and recall_regen_active
                )
                if all_alive_signals:
                    if self._alive_streak == 0:
                        self._first_alive_ts = float(t)
                    self._alive_streak += 1
                    if self._alive_streak >= self.confirm_frames:
                        respawn_ts = self._first_alive_ts if self._first_alive_ts is not None else float(t)
                        self.state = "ALIVE"
                        self.last_countdown = None
                        self.last_countdown_t = None
                        self._alive_streak = 0
                        self._first_alive_ts = None
                        if self.confirmed_intervals:
                            td, _ = self.confirmed_intervals[-1]
                            self.confirmed_intervals[-1] = (td, respawn_ts)
                        respawn_confirmed_now = True
                else:
                    # Intermittent missing OCR or unreliable confirmation -> remain DEAD, keep last_countdown intact
                    self._alive_streak = 0
                    self._first_alive_ts = None

        return {
            "state": self.state,
            "is_dead": self.state == "DEAD",
            "death_confirmed": death_confirmed_now,
            "respawn_confirmed": respawn_confirmed_now,
            "countdown_decreasing": countdown_decreasing,
            "countdown_rejected": countdown_rejected,
            "last_countdown": self.last_countdown,
            "respawn_timestamp": self.confirmed_intervals[-1][1] if (respawn_confirmed_now and self.confirmed_intervals) else None,
        }
