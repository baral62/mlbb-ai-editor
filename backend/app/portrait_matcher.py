from __future__ import annotations

"""
Lightweight, local OpenCV Wanwan portrait recognizer (low-memory, Termux-friendly).
Uses multi-scale normalized cross-correlation (TM_CCOEFF_NORMED) with a circular mask
plus compact HSV histogram correlation. Never relies on ally ring color or generic
edge density as proof of Wanwan ownership.
"""

from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import DATA_DIR

WANWAN_REF_DIR = DATA_DIR / "wanwan_refs"
WANWAN_REF_DIR.mkdir(parents=True, exist_ok=True)

# Matching thresholds (combined template + HSV histogram score in [0, 1])
MATCH_CONFIRMED_THRESHOLD = 0.72
MATCH_UNCERTAIN_LOW = 0.45
MIN_PORTRAIT_CONTRAST = 12.0  # std dev of grayscale crop below this => unreadable/blank


def _circular_mask(size: int) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.uint8)
    center = size // 2
    radius = max(1, int(size * 0.44))
    cv2.circle(mask, (center, center), radius, 255, -1)
    return mask


def _hsv_hist(bgr: np.ndarray, mask: Optional[np.ndarray] = None) -> np.ndarray:
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    hist = cv2.calcHist([hsv], [0, 1], mask, [16, 8], [0, 180, 0, 256])
    cv2.normalize(hist, hist, alpha=0.0, beta=1.0, norm_type=cv2.NORM_MINMAX)
    return hist


def _is_readable(crop: np.ndarray) -> bool:
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if h < 16 or w < 16:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) >= MIN_PORTRAIT_CONTRAST


class WanwanPortraitMatcher:
    """
    Matches Wanwan's hero portrait in native-resolution killer and assist banner crops
    against one or more local reference templates (from data/wanwan_refs/ or extracted
    from the video's POV HUD).
    """

    def __init__(self, templates: Optional[List[np.ndarray]] = None) -> None:
        self.templates: List[np.ndarray] = []
        if templates:
            for t in templates:
                if t is not None and t.size > 0:
                    self.templates.append(cv2.resize(t, (48, 48), interpolation=cv2.INTER_AREA))
        else:
            self._load_disk_templates()
        self._mask48 = _circular_mask(48)
        self._template_hists = [_hsv_hist(t, self._mask48) for t in self.templates]

    def _load_disk_templates(self) -> None:
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for p in sorted(WANWAN_REF_DIR.glob(ext)):
                img = cv2.imread(str(p), cv2.IMREAD_COLOR)
                if img is not None and img.size > 0:
                    self.templates.append(cv2.resize(img, (48, 48), interpolation=cv2.INTER_AREA))

    @property
    def has_templates(self) -> bool:
        return len(self.templates) > 0

    def _score_patch(self, patch_bgr: np.ndarray) -> float:
        """Compare a single square portrait patch (resized to 48x48) against all Wanwan templates."""
        if not self.templates or not _is_readable(patch_bgr):
            return 0.0
        resized = cv2.resize(patch_bgr, (48, 48), interpolation=cv2.INTER_AREA)
        patch_hist = _hsv_hist(resized, self._mask48)
        best = 0.0
        for tpl, tpl_hist in zip(self.templates, self._template_hists):
            # Normalized cross-correlation on circular-masked portrait interior
            res = cv2.matchTemplate(resized, tpl, cv2.TM_CCOEFF_NORMED, mask=self._mask48)
            tm_score = max(0.0, min(1.0, float(res[0][0])))
            hist_corr = max(0.0, min(1.0, float(cv2.compareHist(patch_hist, tpl_hist, cv2.HISTCMP_CORREL))))
            combined = 0.70 * tm_score + 0.30 * hist_corr
            if combined > best:
                best = combined
        return round(best, 4)

    def match_region(self, roi_bgr: np.ndarray, scales: Tuple[int, ...] = (32, 40, 48, 56)) -> Dict[str, Any]:
        """
        Slide a multi-scale window across a native-resolution killer or assist portrait ROI
        to find the best match for Wanwan's portrait.
        Returns: {matched, uncertain, readable, score, reason}.
        """
        if not _is_readable(roi_bgr):
            return {
                "matched": False,
                "uncertain": True,
                "readable": False,
                "score": 0.0,
                "reason": "Portrait region is unreadable or too low contrast.",
            }
        if not self.has_templates:
            return {
                "matched": False,
                "uncertain": True,
                "readable": True,
                "score": 0.0,
                "reason": "No local Wanwan portrait template loaded.",
            }

        rh, rw = roi_bgr.shape[:2]
        best_score = 0.0

        # Direct centered square check (common for killer portrait crop)
        side = min(rh, rw)
        cy, cx = rh // 2, rw // 2
        y0 = max(0, cy - side // 2)
        x0 = max(0, cx - side // 2)
        best_score = max(best_score, self._score_patch(roi_bgr[y0 : y0 + side, x0 : x0 + side]))

        # Fast exact multi-scale OpenCV template matching across the full ROI (1-pixel precision)
        for sz in scales:
            if sz > rh or sz > rw:
                continue
            mask_sz = _circular_mask(sz)
            for tpl, tpl_hist in zip(self.templates, self._template_hists):
                tpl_sz = cv2.resize(tpl, (sz, sz), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(roi_bgr, tpl_sz, cv2.TM_CCOEFF_NORMED, mask=mask_sz)
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                tm_score = max(0.0, min(1.0, float(max_val)))
                if tm_score <= 0.2:
                    continue
                mx, my = max_loc
                patch = roi_bgr[my : my + sz, mx : mx + sz]
                if not _is_readable(patch):
                    continue
                patch_hist = _hsv_hist(cv2.resize(patch, (48, 48), interpolation=cv2.INTER_AREA), self._mask48)
                hist_corr = max(0.0, min(1.0, float(cv2.compareHist(patch_hist, tpl_hist, cv2.HISTCMP_CORREL))))
                combined = round(0.70 * tm_score + 0.30 * hist_corr, 4)
                if combined > best_score:
                    best_score = combined
            if best_score >= 0.90:
                break

        if best_score >= MATCH_CONFIRMED_THRESHOLD:
            return {
                "matched": True,
                "uncertain": False,
                "readable": True,
                "score": best_score,
                "reason": f"Wanwan portrait matched (score={best_score:.2f}).",
            }
        if best_score >= MATCH_UNCERTAIN_LOW:
            return {
                "matched": False,
                "uncertain": True,
                "readable": True,
                "score": best_score,
                "reason": f"Ambiguous portrait similarity (score={best_score:.2f}).",
            }
        return {
            "matched": False,
            "uncertain": False,
            "readable": True,
            "score": best_score,
            "reason": f"Portrait does not match Wanwan (score={best_score:.2f}).",
        }


def crop_banner_portrait_regions(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Extract native-resolution killer portrait ROI and assist portrait strip ROI
    from the MLBB top-center notification banner area.
    """
    h, w = frame.shape[:2]
    # Left side of top-center banner: killer hero portrait
    killer_roi = frame[int(h * 0.06) : int(h * 0.26), int(w * 0.16) : int(w * 0.36)]
    # Below/beside killer portrait: small circular assist portraits
    assist_roi = frame[int(h * 0.22) : int(h * 0.34), int(w * 0.24) : int(w * 0.76)]
    return killer_roi, assist_roi
