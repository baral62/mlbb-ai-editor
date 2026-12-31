from __future__ import annotations

"""
Lightweight, local OpenCV Wanwan portrait recognizer (low-memory, Termux-friendly).
Supports multiple local reference templates in data/wanwan_refs/ for different Wanwan
skins, HUD scales, and compressed gameplay.

Combines three complementary local signals (no external APIs):
1. Circular-masked normalized cross-correlation (TM_CCOEFF_NORMED) on lightly smoothed patches
   (absorbs H.264/JPEG blockiness and mild blur).
2. Circular-masked 16x8 Hue-Saturation histogram correlation (robust to small shifts & blur).
3. Circular-masked 8-bin gradient orientation histogram (robust to brightness/compression shifts).

Never treats ally ring color or generic assist portrait presence as proof of Wanwan ownership.
"""

import re
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .config import BASE_DIR, DATA_DIR

TRACKED_WANWAN_REF_DIR = (BASE_DIR / "data" / "wanwan_refs").resolve()
WANWAN_REF_DIR = (DATA_DIR / "wanwan_refs").resolve()
WANWAN_REF_DIR.mkdir(parents=True, exist_ok=True)


def _reference_dirs() -> List[Path]:
    dirs: List[Path] = []
    for d in (TRACKED_WANWAN_REF_DIR, WANWAN_REF_DIR):
        rd = d.resolve()
        if rd not in dirs and rd.exists():
            dirs.append(rd)
    return dirs


def _iter_reference_files() -> List[Path]:
    seen: set[Path] = set()
    files: List[Path] = []
    for d in _reference_dirs():
        for ext in ("*.png", "*.jpg", "*.jpeg", "*.webp"):
            for p in sorted(d.glob(ext)):
                rp = p.resolve()
                if rp not in seen and rp.is_file():
                    seen.add(rp)
                    files.append(rp)
    return files


# Calibrated MLBB top-center notification banner portrait ROIs (normalized x0, y0, x1, y1)
# Verified against real 2000x923 mobile frames while also covering standard 16:9 HUD layouts
KILLER_PORTRAIT_ROI = (0.34, 0.16, 0.44, 0.28)
VICTIM_PORTRAIT_ROI = (0.56, 0.16, 0.66, 0.28)
ASSIST_PORTRAIT_ROI = (0.35, 0.25, 0.65, 0.35)

# Matching thresholds (combined score in [0, 1])
MATCH_CONFIRMED_THRESHOLD = 0.68
MATCH_UNCERTAIN_LOW = 0.45
MIN_PORTRAIT_CONTRAST = 12.0  # grayscale std dev below this => unreadable/blank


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


def _grad_hist(bgr: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """8-bin Sobel gradient orientation histogram inside circular mask (compression/brightness robust)."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    bins = ((ang % 180.0) / 22.5).astype(np.int32)
    bins = np.clip(bins, 0, 7)
    m_bool = mask > 0
    hist = np.bincount(bins[m_bool], weights=mag[m_bool], minlength=8).astype(np.float32)
    total = float(np.sum(hist)) or 1.0
    return hist / total


def _is_readable(crop: np.ndarray) -> bool:
    if crop is None or crop.size == 0:
        return False
    h, w = crop.shape[:2]
    if h < 16 or w < 16:
        return False
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    return float(np.std(gray)) >= MIN_PORTRAIT_CONTRAST


def _prep_48(bgr: np.ndarray) -> np.ndarray:
    resized = cv2.resize(bgr, (48, 48), interpolation=cv2.INTER_AREA)
    return cv2.GaussianBlur(resized, (3, 3), 0)


class WanwanPortraitMatcher:
    """
    Matches Wanwan's hero portrait in native-resolution killer and assist banner crops
    against one or more local reference templates (skins, HUD scales, compressed frames).
    """

    def __init__(self, templates: Optional[List[np.ndarray]] = None) -> None:
        self.templates: List[np.ndarray] = []
        self._mask48 = _circular_mask(48)
        if templates is not None:
            for t in templates:
                if t is not None and t.size > 0:
                    self.templates.append(_prep_48(t))
        else:
            self._load_disk_templates()
        self._template_hists = [_hsv_hist(t, self._mask48) for t in self.templates]
        self._template_grads = [_grad_hist(t, self._mask48) for t in self.templates]

    def _load_disk_templates(self) -> None:
        WANWAN_REF_DIR.mkdir(parents=True, exist_ok=True)
        for p in _iter_reference_files():
            img = cv2.imread(str(p), cv2.IMREAD_COLOR)
            if img is not None and img.size > 0:
                self.templates.append(_prep_48(img))

    @property
    def has_templates(self) -> bool:
        return len(self.templates) > 0

    def _score_patch(self, patch_bgr: np.ndarray) -> float:
        """Compare a single square portrait patch against all loaded Wanwan templates."""
        if not self.templates or not _is_readable(patch_bgr):
            return 0.0
        pre = _prep_48(patch_bgr)
        p_hist = _hsv_hist(pre, self._mask48)
        p_grad = _grad_hist(pre, self._mask48)
        best = 0.0
        for tpl, t_hist, t_grad in zip(self.templates, self._template_hists, self._template_grads):
            res = cv2.matchTemplate(pre, tpl, cv2.TM_CCOEFF_NORMED, mask=self._mask48)
            res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
            tm_score = max(0.0, min(1.0, float(res[0][0])))
            hist_corr = max(0.0, min(1.0, float(cv2.compareHist(p_hist, t_hist, cv2.HISTCMP_CORREL))))
            grad_sim = float(np.sum(np.minimum(p_grad, t_grad)))
            combined = 0.55 * tm_score + 0.25 * hist_corr + 0.20 * grad_sim
            if combined > best:
                best = combined
        return round(best, 4)

    def match_region(self, roi_bgr: np.ndarray, scales: Tuple[int, ...] = (28, 36, 44, 52)) -> Dict[str, Any]:
        """
        Multi-scale OpenCV template matching across a native-resolution killer or assist ROI.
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
                "reason": "No local Wanwan portrait template loaded in data/wanwan_refs/.",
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
        roi_smooth = cv2.GaussianBlur(roi_bgr, (3, 3), 0)
        for sz in scales:
            if sz > rh or sz > rw:
                continue
            mask_sz = _circular_mask(sz)
            for tpl, t_hist, t_grad in zip(self.templates, self._template_hists, self._template_grads):
                tpl_sz = cv2.resize(tpl, (sz, sz), interpolation=cv2.INTER_AREA)
                res = cv2.matchTemplate(roi_smooth, tpl_sz, cv2.TM_CCOEFF_NORMED, mask=mask_sz)
                res = np.nan_to_num(res, nan=0.0, posinf=0.0, neginf=0.0)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                tm_score = max(0.0, min(1.0, float(max_val)))
                if tm_score <= 0.2:
                    continue
                mx, my = max_loc
                patch = roi_bgr[my : my + sz, mx : mx + sz]
                if not _is_readable(patch):
                    continue
                pre = _prep_48(patch)
                p_hist = _hsv_hist(pre, self._mask48)
                p_grad = _grad_hist(pre, self._mask48)
                hist_corr = max(0.0, min(1.0, float(cv2.compareHist(p_hist, t_hist, cv2.HISTCMP_CORREL))))
                grad_sim = float(np.sum(np.minimum(p_grad, t_grad)))
                combined = round(0.55 * tm_score + 0.25 * hist_corr + 0.20 * grad_sim, 4)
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
    Extract native-resolution killer portrait ROI (left) and assist portrait strip ROI (below)
    from the MLBB top-center notification banner area.
    """
    h, w = frame.shape[:2]
    kx0, ky0, kx1, ky1 = KILLER_PORTRAIT_ROI
    ax0, ay0, ax1, ay1 = ASSIST_PORTRAIT_ROI
    killer_roi = frame[int(h * ky0) : int(h * ky1), int(w * kx0) : int(w * kx1)]
    assist_roi = frame[int(h * ay0) : int(h * ay1), int(w * ax0) : int(w * ax1)]
    return killer_roi, assist_roi


def crop_all_banner_portraits(frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Extract native-resolution (killer_left_roi, victim_right_roi, assist_below_roi)
    from the MLBB top-center notification banner.
    """
    h, w = frame.shape[:2]
    kx0, ky0, kx1, ky1 = KILLER_PORTRAIT_ROI
    vx0, vy0, vx1, vy1 = VICTIM_PORTRAIT_ROI
    ax0, ay0, ax1, ay1 = ASSIST_PORTRAIT_ROI
    killer_roi = frame[int(h * ky0) : int(h * ky1), int(w * kx0) : int(w * kx1)]
    victim_roi = frame[int(h * vy0) : int(h * vy1), int(w * vx0) : int(w * vx1)]
    assist_roi = frame[int(h * ay0) : int(h * ay1), int(w * ax0) : int(w * ax1)]
    return killer_roi, victim_roi, assist_roi


def detect_victim_portrait(victim_roi: np.ndarray) -> bool:
    """
    Detect whether a defeated enemy hero portrait (circular frame with red slash/border)
    is present on the right side of a kill banner.
    """
    if not _is_readable(victim_roi):
        return False
    hsv = cv2.cvtColor(victim_roi, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_slash = ((hue <= 12) | (hue >= 165)) & (sat > 95) & (val > 80)
    return float(np.mean(red_slash)) > 0.035


def list_reference_templates() -> List[Dict[str, Any]]:
    WANWAN_REF_DIR.mkdir(parents=True, exist_ok=True)
    items: List[Dict[str, Any]] = []
    for p in _iter_reference_files():
        img = cv2.imread(str(p), cv2.IMREAD_COLOR)
        h, w = (img.shape[:2] if img is not None else (0, 0))
        items.append({
            "filename": p.name,
            "width": int(w),
            "height": int(h),
            "size_bytes": p.stat().st_size,
        })
    return items


def save_reference_template_bytes(raw_bytes: bytes, label: str = "wanwan") -> Dict[str, Any]:
    """Validate and save a native-resolution Wanwan portrait crop into data/wanwan_refs/."""
    WANWAN_REF_DIR.mkdir(parents=True, exist_ok=True)
    arr = np.frombuffer(raw_bytes, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or not _is_readable(img):
        raise ValueError("Invalid or unreadable portrait image (minimum 16x16 with visible detail).")
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label.strip())[:32] or "wanwan"
    fname = f"{safe_label}_{uuid.uuid4().hex[:6]}.png"
    out_path = WANWAN_REF_DIR / fname
    cv2.imwrite(str(out_path), img)
    h, w = img.shape[:2]
    return {"filename": fname, "width": int(w), "height": int(h), "size_bytes": out_path.stat().st_size}


def save_reference_template_from_video(
    video_path: Path,
    timestamp_sec: float,
    region: str = "killer",
    label: str = "wanwan_frame",
    custom_box: Optional[Tuple[float, float, float, float]] = None,
) -> Dict[str, Any]:
    """
    Local calibration helper: extract a native-resolution portrait crop directly from an
    uploaded gameplay video frame at `timestamp_sec` and save to data/wanwan_refs/.
    """
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError("Could not open video for calibration.")
    try:
        cap.set(cv2.CAP_PROP_POS_MSEC, max(0.0, float(timestamp_sec)) * 1000.0)
        ok, frame = cap.read()
        if not ok or frame is None:
            raise ValueError(f"Could not read frame at {timestamp_sec}s.")
    finally:
        cap.release()

    h, w = frame.shape[:2]
    if region == "killer":
        crop, _ = crop_banner_portrait_regions(frame)
    elif region == "assist":
        _, crop = crop_banner_portrait_regions(frame)
    elif region == "custom" and custom_box is not None:
        x0, y0, x1, y1 = custom_box
        crop = frame[
            max(0, int(h * y0)) : min(h, int(h * y1)),
            max(0, int(w * x0)) : min(w, int(w * x1)),
        ]
    else:
        raise ValueError("region must be 'killer', 'assist', or 'custom' with custom_box.")

    if not _is_readable(crop):
        raise ValueError("Extracted frame crop is unreadable or too low contrast.")

    ok_enc, buf = cv2.imencode(".png", crop)
    if not ok_enc:
        raise RuntimeError("Failed to encode portrait crop.")
    return save_reference_template_bytes(buf.tobytes(), label=label)


def delete_reference_template(filename: str) -> bool:
    safe = Path(filename).name
    p = WANWAN_REF_DIR / safe
    if p.exists() and p.is_file():
        p.unlink()
        return True
    return False
