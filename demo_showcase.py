import argparse
import json
import random
import re
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import cv2
import numpy as np

from configs.params import (
    HAZARD_FACE_DIST_THRESH,
    HAZARD_HAND_DIST_THRESH,
    HAZARD_SPARK_RATIO_THRESH,
    HEAD_LOCAL_CLASSES,
    HEAVY_INDUSTRIAL_PPE_CLASSES,
    PATCH_DARK_VALUE_THRESH,
    PATCH_MIN_DIM,
    PATCH_UNCERTAIN_PROB_RANGE,
    PPE_EYE_PROTECTING_CLASSES,
    PPE_FACE_PROTECTING_CLASSES,
    PPE_VEST_PROTECTING_CLASSES,
    RESULTS_DIR,
    SH17_DIR,
)
from src.data_loader import SH17DataLoader, box_overlap_ratio
from src.hsv_contour import (
    extract_hsv_patch_artifacts,
    render_hog_orientation_canvas,
)
from src.hog_models import predict_single_patch
from src.haar_detector import HaarCascadeAnalyzer
from src.hazard_analyzer import box_center, euclidean_dist, compute_true_spark_ratio

DEMO_DIR = ROOT_DIR / "demo_images"
SCENES_META_PATH = DEMO_DIR / "demo_scenes.json"

COL_GREEN = (40, 215, 40)     # 1: Korumalı
COL_RED = (45, 55, 240)       # 0: Korumasız
COL_AMBER = (0, 185, 255)     # -1: Belirsiz (Kafa Dönük / Silüet / Kadraj Dışı)
COL_CYAN = (255, 210, 0)      # Alet / Ekipman
COL_WHITE = (245, 245, 245)

_CLAHE = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
_DOME_CLOSE_KERNEL = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
_RANK_PRIMARY_CLASSES = frozenset(("helmet", "tools", *PPE_VEST_PROTECTING_CLASSES))
_RANK_SECONDARY_CLASSES = frozenset(("head", "face", *PPE_FACE_PROTECTING_CLASSES))

_HAAR_ANALYZER_CACHE: Optional[HaarCascadeAnalyzer] = None
_META_INDEX_CACHE: Tuple[Optional[int], str, Dict[str, List[Dict]]] = (None, "", {})


def _get_haar_analyzer() -> HaarCascadeAnalyzer:
    global _HAAR_ANALYZER_CACHE
    if _HAAR_ANALYZER_CACHE is None:
        _HAAR_ANALYZER_CACHE = HaarCascadeAnalyzer()
    return _HAAR_ANALYZER_CACHE


def _lookup_cached_scene_boxes(clean_stem: str) -> Optional[List[Dict]]:
    global _META_INDEX_CACHE
    if not SCENES_META_PATH.exists():
        return None
    try:
        mtime_ns = SCENES_META_PATH.stat().st_mtime_ns
        meta_key = str(SCENES_META_PATH)
        if _META_INDEX_CACHE[0] != mtime_ns or _META_INDEX_CACHE[1] != meta_key:
            with open(SCENES_META_PATH, "r", encoding="utf-8") as f:
                cached_pool = json.load(f)
            by_stem = {
                item["stem"]: item["boxes"]
                for item in cached_pool
                if item.get("stem") and item.get("boxes")
            }
            _META_INDEX_CACHE = (mtime_ns, meta_key, by_stem)
        return _META_INDEX_CACHE[2].get(clean_stem)
    except (OSError, json.JSONDecodeError):
        return None


def resolve_scene_annotations(img_path: Path, img_bgr: np.ndarray) -> Tuple[List[Dict], str]:
    """
    1) Fotoğraf demo_images dışından (örn. data/raw/sh17/images veya Masaüstü) seçilmiş olsa bile
       dosya adından SH17 etiketlerini (.xml veya .txt) otomatik bulup yükler!
    2) Eğer fotoğraf SH17 veri setinde hiç yoksa (sunumda internetten indirilen rastgele görsel),
       Haar + HSV Kontur + HOG çoklu işçi tarayıcısını çalıştırarak tüm işçileri otomatik bulur.
    """
    raw_stem = img_path.stem
    # 'scene_05_pexels-photo-12345' gibi önekler varsa temizle
    clean_stem = re.sub(r"^scene_\d+_", "", raw_stem)
    h_img, w_img = img_bgr.shape[:2]

    # A. Önce data/raw/sh17 altında gerçek etiket dosyası var mı kontrol et
    if SH17_DIR.exists():
        xml_candidate = SH17_DIR / "voc_labels" / f"{clean_stem}.xml"
        txt_candidate = SH17_DIR / "labels" / f"{clean_stem}.txt"
        if xml_candidate.exists() or txt_candidate.exists():
            loader = SH17DataLoader(SH17_DIR)
            parsed = loader.parse_annotations(clean_stem, w_img, h_img, min_box_size=18)
            if parsed:
                box_list = [
                    {
                        "class_name": b.class_name,
                        "coords": [int(b.xmin), int(b.ymin), int(b.xmax), int(b.ymax)]
                    }
                    for b in parsed
                ]
                return box_list, clean_stem

    # B. demo_scenes.json önbelleğinde bu stem kayıtlı mı kontrol et
    cached_boxes = _lookup_cached_scene_boxes(clean_stem)
    if cached_boxes is not None:
        return cached_boxes, clean_stem

    # C. Veri setinde olmayan tamamen harici fotoğraf: Çoklu İşçi ve KKD Tarayıcısını çalıştır
    wild_boxes = _get_haar_analyzer().detect_all_workers_in_wild_image(img_bgr)
    return wild_boxes, clean_stem


def draw_hog_orientations(gray_img: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """Delegates to shared render_hog_orientation_canvas in src.hsv_contour."""
    return render_hog_orientation_canvas(gray_img, cell_size=cell_size)


def rects_intersect(r1: Tuple[int, int, int, int], r2: Tuple[int, int, int, int]) -> bool:
    return not (r1[2] < r2[0] or r1[0] > r2[2] or r1[3] < r2[1] or r1[1] > r2[3])


def draw_detailed_roi_box(
    canvas_img: np.ndarray,
    rect_scaled: Tuple[int, int, int, int],
    tag_title: str,
    color: Tuple[int, int, int],
    occupied_label_rects: List[Tuple[int, int, int, int]],
    fill_alpha: float = 0.16
) -> None:
    h_c, w_c = canvas_img.shape[:2]
    x1, y1, x2, y2 = rect_scaled
    x1, y1 = max(2, x1), max(2, y1)
    x2, y2 = min(w_c - 2, x2), min(h_c - 2, y2)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return

    roi = canvas_img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, fill_alpha, roi, 1.0 - fill_alpha, 0, roi)

    cv2.rectangle(canvas_img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    bw, bh = x2 - x1, y2 - y1
    corner_len = max(7, min(20, int(min(bw, bh) * 0.28)))
    t = 2
    cv2.line(canvas_img, (x1, y1), (x1 + corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x1, y1), (x1, y1 + corner_len), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y1), (x2 - corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y1), (x2, y1 + corner_len), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x1, y2), (x1 + corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x1, y2), (x1, y2 - corner_len), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y2), (x2 - corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y2), (x2, y2 - corner_len), color, t, cv2.LINE_AA)

    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(canvas_img, (cx - 4, cy), (cx + 4, cy), color, 1, cv2.LINE_AA)
    cv2.line(canvas_img, (cx, cy - 4), (cx, cy + 4), color, 1, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.41
    (tw, th), _ = cv2.getTextSize(tag_title, font, font_scale, 1)
    box_w = tw + 10
    box_h = th + 8

    lbl_x1 = max(2, min(x1, w_c - box_w - 2))
    lbl_y1 = y1 - box_h - 2 if y1 - box_h - 4 > 4 else y1 + 2
    candidate = (lbl_x1, lbl_y1, lbl_x1 + box_w, lbl_y1 + box_h)

    shift_step = box_h + 3
    for _ in range(10):
        if any(rects_intersect(candidate, occ) for occ in occupied_label_rects):
            new_y1 = candidate[1] + shift_step
            if new_y1 + box_h > h_c - 68:
                new_y1 = max(4, candidate[1] - shift_step * 2)
            candidate = (lbl_x1, new_y1, lbl_x1 + box_w, new_y1 + box_h)
        else:
            break

    occupied_label_rects.append(candidate)
    lx1, ly1, lx2, ly2 = candidate
    cv2.rectangle(canvas_img, (lx1, ly1), (lx2, ly2), (18, 18, 18), -1)
    cv2.rectangle(canvas_img, (lx1, ly1), (lx2, ly2), color, 1, cv2.LINE_AA)
    cv2.putText(canvas_img, tag_title, (lx1 + 5, ly2 - 5), font, font_scale, COL_WHITE, 1, cv2.LINE_AA)


def draw_spatial_context_info_box(
    scene_canvas: np.ndarray,
    pos_summary: str,
    interaction_summary: str,
    reason_summary: str,
    is_hazard: bool
) -> None:
    h_s, w_s = scene_canvas.shape[:2]
    box_h = 64
    box_w = min(w_s - 16, 630)
    x1, y1 = 8, max(8, h_s - box_h - 8)
    x2, y2 = x1 + box_w, y1 + box_h

    sub = scene_canvas[y1:y2, x1:x2]
    dark_bg = np.full_like(sub, (18, 18, 18), dtype=np.uint8)
    cv2.addWeighted(dark_bg, 0.82, sub, 0.18, 0, sub)

    border_col = COL_RED if is_hazard else COL_GREEN
    cv2.rectangle(scene_canvas, (x1, y1), (x2, y2), border_col, 2, cv2.LINE_AA)

    cv2.putText(scene_canvas, f"KONUM & OLCEK : {pos_summary}", (x1 + 10, y1 + 18),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (210, 230, 255), 1, cv2.LINE_AA)
    cv2.putText(scene_canvas, f"UZAMSAL ILISKI: {interaction_summary}", (x1 + 10, y1 + 37),
                cv2.FONT_HERSHEY_SIMPLEX, 0.41, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(scene_canvas, f"KARAR NEDENI  : {reason_summary}", (x1 + 10, y1 + 56),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, COL_AMBER if is_hazard else COL_GREEN, 1, cv2.LINE_AA)


def assign_objects_to_target_person(
    target_idx: int,
    ranked_persons: List[Tuple[int, int, int, int]],
    boxes: List[Dict]
) -> Dict[str, List[Tuple[int, int, int, int]]]:
    local_by_cls: Dict[str, List[Tuple[int, int, int, int]]] = {}

    for b in boxes:
        c_name = b["class_name"]
        if c_name == "person":
            continue
        coords = tuple(b["coords"])
        item_pt = box_center(coords)
        item_h = max(1, coords[3] - coords[1])

        best_p_idx = -1
        best_score = -1e9

        for idx, p_box in enumerate(ranked_persons):
            ov = box_overlap_ratio(coords, p_box)
            px1, py1, px2, py2 = p_box
            pw, ph = max(1, px2 - px1), max(1, py2 - py1)

            in_x = (px1 - 0.08 * pw) <= item_pt[0] <= (px2 + 0.08 * pw)
            in_y = (py1 - 0.08 * ph) <= item_pt[1] <= (py2 + 0.08 * ph)
            if ov < 0.20 and not (in_x and in_y):
                continue

            if c_name in HEAD_LOCAL_CLASSES:
                if item_pt[1] > (py1 + 0.44 * ph):
                    continue
                if (item_h / float(ph)) < 0.05:
                    continue

            p_area = float(pw * ph)
            tightness_bonus = 1.0 / np.log10(max(10.0, p_area))
            score = (ov * 3.0) + (tightness_bonus * 2.0)

            if score > best_score:
                best_score = score
                best_p_idx = idx

        if best_p_idx == target_idx:
            local_by_cls.setdefault(c_name, []).append(coords)

    return local_by_cls


def detect_backlight_helmet_dome(gray_img: np.ndarray) -> Tuple[bool, np.ndarray, float, float]:
    h, w = gray_img.shape
    center_mean = float(np.mean(gray_img[h // 4: 3 * h // 4, w // 4: 3 * w // 4]))
    top_border = np.concatenate([
        gray_img[:h // 4, :].ravel(),
        gray_img[:, :w // 5].ravel(),
        gray_img[:, 4 * w // 5:].ravel()
    ])
    border_mean = float(np.mean(top_border))

    is_backlight = (center_mean < 85.0) and ((border_mean - center_mean) > 18.0)
    if not is_backlight:
        return False, np.zeros_like(gray_img), 0.0, 0.0

    blurred = cv2.GaussianBlur(gray_img, (5, 5), 0)
    _, sil_mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    sil_mask = cv2.morphologyEx(sil_mask, cv2.MORPH_CLOSE, _DOME_CLOSE_KERNEL)

    dome_roi = sil_mask[:int(h * 0.75), :]
    contours, _ = cv2.findContours(dome_roi, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return False, sil_mask, 0.0, 0.0

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < (h * w * 0.12):
        return False, sil_mask, 0.0, 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    perim = float(cv2.arcLength(cnt, True))

    solidity = area / hull_area if hull_area > 0 else 0.0
    circularity = (4.0 * np.pi * area) / (perim * perim) if perim > 0 else 0.0

    is_helmet_dome = (solidity >= 0.78) and (circularity >= 0.32)
    return is_helmet_dome, sil_mask, solidity, circularity


def _build_strip_header(
    width: int,
    top_text: str,
    top_color: Tuple[int, int, int],
    top_scale: float,
    bottom_text: str,
    bottom_color: Tuple[int, int, int]
) -> np.ndarray:
    header = np.zeros((42, width, 3), dtype=np.uint8)
    header[:] = (36, 36, 36)
    cv2.putText(header, top_text, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, top_scale, top_color, 1, cv2.LINE_AA)
    cv2.putText(header, bottom_text, (8, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.40, bottom_color, 1, cv2.LINE_AA)
    return header


def evaluate_region_with_uncertainty(
    patch_bgr: Optional[np.ndarray],
    title_prefix: str,
    task_name: str,
    uncertainty_reason: Optional[str] = None,
    has_verified_protection: bool = False
) -> Tuple[np.ndarray, int, float, str]:
    tile_w, tile_h = 93, 74

    if patch_bgr is not None and patch_bgr.size > 0 and uncertainty_reason is None:
        h_p, w_p = patch_bgr.shape[:2]
        if min(h_p, w_p) < PATCH_MIN_DIM:
            uncertainty_reason = f"Cok Uzak / Dusuk Cozunurluk ({w_p}x{h_p}px)"

    if patch_bgr is None or patch_bgr.size == 0 or uncertainty_reason is not None:
        reason = uncertainty_reason or "Bolge Kadraj Disi"
        blank_tile = np.zeros((tile_h, tile_w, 3), dtype=np.uint8)
        blank_tile[:] = (32, 32, 32)
        cv2.line(blank_tile, (18, 14), (tile_w - 18, tile_h - 14), COL_AMBER, 2, cv2.LINE_AA)
        cv2.line(blank_tile, (tile_w - 18, 14), (18, tile_h - 14), COL_AMBER, 2, cv2.LINE_AA)

        first_tile = cv2.resize(patch_bgr, (tile_w, tile_h)) if (patch_bgr is not None and patch_bgr.size > 0) else blank_tile.copy()
        strip = np.hstack([first_tile, blank_tile, blank_tile, blank_tile, blank_tile])
        header = _build_strip_header(
            strip.shape[1],
            f"{title_prefix}: BELIRSIZ (-1)", COL_AMBER, 0.44,
            f"Neden: {reason}", (215, 215, 215)
        )
        return np.vstack([header, strip]), -1, 0.0, f"BELIRSIZ ({reason[:18]})"

    orig = cv2.resize(patch_bgr, (64, 64))
    pred, prob = predict_single_patch(orig, task_name=task_name)

    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    clahe = _CLAHE.apply(gray)
    clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)

    _, mask, cnt, feats = extract_hsv_patch_artifacts(orig)

    solidity_val = feats[4]
    circ_val = feats[5]
    hsv_ratio = feats[6]
    used_silhouette_dome = False

    if task_name == "helmet" and hsv_ratio < 0.03:
        is_dome, sil_mask, sil_sol, sil_circ = detect_backlight_helmet_dome(gray)
        if is_dome:
            mask = sil_mask
            solidity_val = sil_sol
            circ_val = sil_circ
            pred = 1
            prob = max(prob, min(0.96, 0.55 + 0.40 * sil_sol))
            used_silhouette_dome = True
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cnt = max(contours, key=cv2.contourArea) if contours else None

    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)
    cnt_vis = orig.copy()
    if cnt is not None:
        hull = cv2.convexHull(cnt)
        cv2.drawContours(cnt_vis, [hull], -1, (0, 0, 255), 1)
        cv2.drawContours(cnt_vis, [cnt], -1, (0, 255, 0), 2)

    hog_vis = render_hog_orientation_canvas(clahe, cell_size=8)

    decision_conf = prob if pred == 1 else (1.0 - prob)
    status = pred
    short_tag = f"{'VAR' if pred == 1 else 'YOK'} (%{decision_conf*100:.0f})"
    mode_suffix = " [Siluet Kubbe]" if used_silhouette_dome else ""
    status_str = f"{'KORUMALI (1)' if pred == 1 else 'KORUMASIZ (0)'}{mode_suffix} | Guven: %{decision_conf*100:.1f}"
    status_col = COL_GREEN if pred == 1 else COL_RED

    # Dusuk isik / siluet veya sinir olasilik bolgesi icin BELIRSIZ (-1) kontrolu
    if not used_silhouette_dome:
        if feats[8] < PATCH_DARK_VALUE_THRESH:
            status = -1
            status_str = f"BELIRSIZ (-1) | Dusuk Isik / Siluet (V={feats[8]:.2f})"
            short_tag = "BELIRSIZ (Siluet)"
            status_col = COL_AMBER
        elif PATCH_UNCERTAIN_PROB_RANGE[0] <= prob <= PATCH_UNCERTAIN_PROB_RANGE[1]:
            status = -1
            status_str = f"BELIRSIZ (-1) | Sinir Skor: %{prob*100:.1f}"
            short_tag = f"BELIRSIZ (%{prob*100:.0f})"
            status_col = COL_AMBER

    tiles = [cv2.resize(t, (tile_w, tile_h)) for t in (orig, clahe_bgr, mask_bgr, cnt_vis, hog_vis)]
    strip = np.hstack(tiles)
    header = _build_strip_header(
        strip.shape[1],
        f"{title_prefix}: {status_str}", status_col, 0.42,
        f"Solidity: {solidity_val:.2f} | Circ: {circ_val:.2f} | HSV Oran: %{hsv_ratio*100:.1f}", (210, 210, 210)
    )
    return np.vstack([header, strip]), status, prob, short_tag


def rank_and_filter_persons(
    all_persons: List[Tuple[int, int, int, int]],
    boxes: List[Dict],
    w_img: int,
    h_img: int
) -> List[Tuple[int, int, int, int]]:
    """
    Sahnedeki tüm geçerli çalışanları (en az %0.8 alan kaplayan veya kafa/KKD etiketi olan)
    korur; sadece etiketsiz ve aşırı küçük arka plan gürültülerini eler.
    """
    if not all_persons:
        return [(0, 0, w_img, h_img)]

    frame_area = float(max(1, w_img * h_img))
    scored = []
    for p_box in all_persons:
        area = float((p_box[2] - p_box[0]) * (p_box[3] - p_box[1]))
        area_ratio = area / frame_area
        part_score = 0
        has_tool_or_ppe = False
        for b in boxes:
            if b["class_name"] == "person":
                continue
            if box_overlap_ratio(tuple(b["coords"]), p_box) > 0.30:
                if b["class_name"] in _RANK_PRIMARY_CLASSES:
                    part_score += 3
                    has_tool_or_ppe = True
                elif b["class_name"] in _RANK_SECONDARY_CLASSES:
                    part_score += 2
        scored.append((part_score, area_ratio, area, has_tool_or_ppe, p_box))

    scored.sort(key=lambda x: (x[0], x[2]), reverse=True)
    # Üzerinde herhangi bir uzuv/KKD etiketi olan (part_score >= 2) ve %0.8'den büyük tüm çalışanları tut
    filtered = [item[4] for item in scored if (item[1] >= 0.008 and item[0] >= 2) or item[3] or item[1] >= 0.045]
    return filtered if filtered else [scored[0][4]]

def _extract_numeric_id(stem: str) -> int:
    digits = "".join(ch for ch in stem if ch.isdigit())
    return int(digits) if digits else random.randint(100000, 999999)


def prepare_cached_demo_pool(pool_size: int = 26, force_rebuild: bool = False) -> List[Dict]:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if SCENES_META_PATH.exists() and not force_rebuild:
        with open(SCENES_META_PATH, "r", encoding="utf-8") as f:
            pool = json.load(f)
        if len(pool) >= 8:
            return pool

    if not (SH17_DIR / "val_files.txt").exists():
        if SCENES_META_PATH.exists():
            with open(SCENES_META_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        return []

    print(f"SH17 test kümesinden {pool_size} sahnelik yüksek doğruluklu demo havuzu oluşturuluyor...")
    for old_scene in DEMO_DIR.glob("scene_*"):
        old_scene.unlink()

    loader = SH17DataLoader(SH17_DIR)
    stems = loader.load_split_stems("val_files.txt")

    candidates = []

    for stem in stems:
        img_path = loader.find_image_path(stem)
        if img_path is None:
            continue
        txt_path = loader.yolo_dir / f"{stem}.txt"
        if not txt_path.exists():
            continue

        try:
            img = cv2.imread(str(img_path))
        except Exception:
            continue
        if img is None:
            continue
        h, w = img.shape[:2]

        hsv_check = cv2.cvtColor(cv2.resize(img, (128, 128)), cv2.COLOR_BGR2HSV)
        if float(np.mean(hsv_check[:, :, 1])) < 20.0:
            continue

        boxes = loader.parse_annotations(stem, w, h, min_box_size=22)
        cls_names = {b.class_name for b in boxes}

        if "person" not in cls_names or "tools" not in cls_names:
            continue
        active_heavy = cls_names.intersection(HEAVY_INDUSTRIAL_PPE_CLASSES)
        if not active_heavy:
            continue

        persons = [b.coords for b in boxes if b.class_name == "person"]
        ranked_p = rank_and_filter_persons(
            persons, [{"class_name": b.class_name, "coords": b.coords} for b in boxes], w, h
        )
        main_p = ranked_p[0]
        local_objs = assign_objects_to_target_person(
            0, ranked_p, [{"class_name": b.class_name, "coords": b.coords} for b in boxes]
        )

        # Ana çalışanın kafası (helmet veya head) kadraj içinde tam olmalı (5059647 gibi boyundan kesik olmamalı)
        head_candidates = local_objs.get("helmet", []) + local_objs.get("head", [])
        if not head_candidates:
            continue
        if head_candidates[0][1] <= 4:
            continue

        px1, py1, px2, py2 = main_p
        p_crop = img[max(0, py1):min(h, py2), max(0, px1):min(w, px2)]
        if p_crop.size == 0 or float(np.mean(p_crop)) < 55.0:
            continue

        score = len(active_heavy) * 3 + (5 if "helmet" in local_objs else 0) + (4 if "safety-vest" in local_objs else 0) + (2 if "gloves" in local_objs else 0)
        candidates.append((score, _extract_numeric_id(stem), stem, img_path, img, boxes))

    candidates.sort(key=lambda x: x[0], reverse=True)
    selected_scenes = []
    used_numeric_ids: List[int] = []

    for score, num_id, stem, img_path, img, boxes in candidates:
        if len(selected_scenes) >= pool_size:
            break
        if any(abs(num_id - uid) < 150 for uid in used_numeric_ids):
            continue

        used_numeric_ids.append(num_id)
        h, w = img.shape[:2]

        max_dim = 1400
        scale_save = min(1.0, max_dim / float(max(h, w)))
        if scale_save < 1.0:
            new_w, new_h = int(w * scale_save), int(h * scale_save)
            img_to_save = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_AREA)
        else:
            img_to_save = img

        dest_name = f"scene_{len(selected_scenes) + 1:02d}_{stem}.jpg"
        dest_path = DEMO_DIR / dest_name
        cv2.imwrite(str(dest_path), img_to_save, [int(cv2.IMWRITE_JPEG_QUALITY), 92])

        box_list = [
            {
                "class_name": b.class_name,
                "coords": [
                    int(b.xmin * scale_save),
                    int(b.ymin * scale_save),
                    int(b.xmax * scale_save),
                    int(b.ymax * scale_save)
                ]
            }
            for b in boxes
        ]
        selected_scenes.append({
            "image_file": dest_name,
            "stem": stem,
            "boxes": box_list
        })

    with open(SCENES_META_PATH, "w", encoding="utf-8") as f:
        json.dump(selected_scenes, f, indent=2)

    print(f"Toplam {len(selected_scenes)} sahne '{DEMO_DIR}' havuzuna kaydedildi.")
    return selected_scenes


def describe_worker_spatial_location(
    p_ref: Tuple[int, int, int, int], w_img: int, h_img: int
) -> str:
    cx, cy = box_center(p_ref)
    horiz = "Sol" if cx < w_img * 0.36 else ("Sag" if cx > w_img * 0.64 else "Merkez")
    vert = "Ust/Yuksek Plan" if cy < h_img * 0.42 else ("Alt Plan" if cy > h_img * 0.68 else "Orta Plan")
    area_ratio = ((p_ref[2] - p_ref[0]) * (p_ref[3] - p_ref[1])) / float(max(1, w_img * h_img)) * 100.0
    plan_scale = "Yakin Cekim" if area_ratio > 28.0 else ("Uzak Cekim" if area_ratio < 8.0 else "Orta Mesafe")
    return f"{horiz}-{vert} ({plan_scale}, Kadraj Orani: %{area_ratio:.1f})"


def _infer_environment_type(local_by_cls: Dict[str, List[Tuple[int, int, int, int]]]) -> str:
    if "medical-suit" in local_by_cls:
        return "Laboratuvar / Temiz Oda"
    if "helmet" in local_by_cls or "safety-vest" in local_by_cls:
        return "Insaat / Endustriyel Uretim"
    return "Atolye / Saha Ortami"


def _crop_safe_rect(
    img_bgr: np.ndarray, rect: Tuple[int, int, int, int], w_img: int, h_img: int
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    x1, y1, x2, y2 = rect
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, max(x1 + 10, x2)), min(h_img, max(y1 + 10, y2))
    return img_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)


def _resolve_worker_rois(
    local_by_cls: Dict[str, List[Tuple[int, int, int, int]]],
    p_ref: Tuple[int, int, int, int],
    w_img: int,
    h_img: int
) -> Tuple[
    Tuple[int, int, int, int], Optional[str],
    Tuple[int, int, int, int], Optional[str],
    Tuple[int, int, int, int], Optional[str]
]:
    px1, py1, px2, py2 = p_ref
    pw, ph = max(1, px2 - px1), max(1, py2 - py1)
    h_uncertain_reason = None
    v_uncertain_reason = None
    m_uncertain_reason = None

    # 1. BAŞ KORUMASI KUTUSU (Kafa kadraj dışıysa maskeyi kafa diye kopyalama!)
    if "helmet" in local_by_cls:
        h_rect = local_by_cls["helmet"][0]
    elif "ear-mufs" in local_by_cls and "head" in local_by_cls:
        h_rect = local_by_cls["head"][0]
    elif "head" in local_by_cls:
        hx1, hy1, hx2, hy2 = local_by_cls["head"][0]
        hw, hh = max(1, hx2 - hx1), max(1, hy2 - hy1)
        h_rect = (
            max(0, int(hx1 - 0.15 * hw)),
            max(0, int(hy1 - 0.32 * hh)),
            min(w_img, int(hx2 + 0.15 * hw)),
            hy2
        )
    else:
        h_rect = (int(px1 + 0.25 * pw), py1, int(px2 - 0.25 * pw), int(py1 + 0.18 * ph))
        h_uncertain_reason = "Kafa Kadraj Disi / Gorunmuyor"

    # 2. YÜZ VE GÖZ KORUMASI KUTUSU
    if "face-mask-medical" in local_by_cls:
        m_rect = local_by_cls["face-mask-medical"][0]
    elif "face-guard" in local_by_cls:
        m_rect = local_by_cls["face-guard"][0]
    elif "face" in local_by_cls:
        m_rect = local_by_cls["face"][0]
    elif "glasses" in local_by_cls:
        gx1, gy1, gx2, gy2 = local_by_cls["glasses"][0]
        gh = max(12, gy2 - gy1)
        m_rect = (max(0, gx1 - 6), max(0, gy1 - int(0.3 * gh)), min(w_img, gx2 + 6), min(h_img, gy2 + int(1.4 * gh)))
    else:
        hx1, hy1, hx2, hy2 = h_rect
        m_rect = (hx1, int(hy1 + (hy2 - hy1) * 0.40), hx2, hy2)
        m_uncertain_reason = "Kafa/Yuz Kadraj Disi" if h_uncertain_reason else "Kafa Donuk / Yuz Gorunmuyor"

    # 3. GÖVDE KORUMASI KUTUSU
    v_rect = next((local_by_cls[cls_name][0] for cls_name in PPE_VEST_PROTECTING_CLASSES if cls_name in local_by_cls), None)
    if v_rect is None:
        head_bottom_y = max(h_rect[3], m_rect[3]) if h_uncertain_reason is None else int(py1 + 0.18 * ph)
        torso_y1 = max(int(py1 + 0.22 * ph), head_bottom_y + 4)
        torso_y2 = min(py2, max(torso_y1 + 20, int(py1 + 0.78 * ph)))

        if (py2 - head_bottom_y) < 35:
            v_rect = (int(px1 + 0.18 * pw), torso_y1, int(px2 - 0.18 * pw), min(h_img, torso_y1 + 40))
            v_uncertain_reason = "Govde Kadraj Disi / Egik Pozisyon"
        else:
            v_rect = (int(px1 + 0.18 * pw), torso_y1, int(px2 - 0.18 * pw), torso_y2)

    return h_rect, h_uncertain_reason, m_rect, m_uncertain_reason, v_rect, v_uncertain_reason


def _assess_spatial_hazards(
    img_bgr: np.ndarray,
    p_ref: Tuple[int, int, int, int],
    local_by_cls: Dict[str, List[Tuple[int, int, int, int]]],
    h_rect: Tuple[int, int, int, int],
    h_stat: int,
    v_stat: int,
    m_stat: int,
    env_type: str,
    w_img: int,
    h_img: int
) -> Dict:
    tool_boxes = local_by_cls.get("tools", [])
    bare_hands = local_by_cls.get("hands", [])
    gloves_boxes = local_by_cls.get("gloves", [])
    eye_boxes = [b for cls_name in PPE_EYE_PROTECTING_CLASSES for b in local_by_cls.get(cls_name, [])]

    has_tool = len(tool_boxes) > 0
    has_gloves = len(gloves_boxes) > 0
    norm_face_dist = 1.0
    norm_hand_dist = 1.0
    spark_ratio = 0.0
    p_diag = float(np.sqrt((p_ref[2] - p_ref[0]) ** 2 + (p_ref[3] - p_ref[1]) ** 2))

    if has_tool:
        t_box = tool_boxes[0]
        tc_orig = box_center(t_box)
        fc_orig = box_center(h_rect)
        if h_stat != -1:
            norm_face_dist = min(1.0, euclidean_dist(tc_orig, fc_orig) / max(1.0, p_diag))
        if not has_gloves and bare_hands:
            closest_hand = min(bare_hands, key=lambda b: euclidean_dist(tc_orig, box_center(b)))
            hc_orig = box_center(closest_hand)
            norm_hand_dist = min(1.0, euclidean_dist(tc_orig, hc_orig) / max(1.0, p_diag))
        spark_ratio = compute_true_spark_ratio(img_bgr, t_box)

    has_eye_prot = len(eye_boxes) > 0 or (m_stat == 1)
    is_lab_env = "Laboratuvar" in env_type
    is_workshop_env = "Atolye" in env_type

    # Ortam duyarlı eksik KKD hesabı: Atölyede alet kullanmayan kişide baret/yelek eksikliği PTD oluşturmaz
    head_missing = 1 if (h_stat == 0 and not is_lab_env and not (is_workshop_env and not has_tool)) else 0
    vest_missing = 1 if (v_stat == 0 and not (is_workshop_env and not has_tool)) else 0
    face_missing = 1 if (m_stat == 0 and not has_eye_prot and has_tool) else 0
    hand_missing = 1 if (has_tool and len(bare_hands) > 0 and not has_gloves and norm_hand_dist < HAZARD_HAND_DIST_THRESH) else 0

    confirmed_missing_ppe = head_missing + vest_missing + face_missing + hand_missing
    uncertain_count = sum(1 for s in (h_stat, v_stat, m_stat) if s == -1)

    hazard_reasons = []
    if has_tool and norm_hand_dist < HAZARD_HAND_DIST_THRESH and not has_gloves:
        hazard_reasons.append(f"Ciplak El-Alet Yakinligi ({norm_hand_dist:.2f} < {HAZARD_HAND_DIST_THRESH})")
    if has_tool and norm_face_dist < HAZARD_FACE_DIST_THRESH and m_stat == 0 and not has_eye_prot:
        hazard_reasons.append(f"Alet Yuze Yakin ({norm_face_dist:.2f} < {HAZARD_FACE_DIST_THRESH}) & Korumasiz")
    if has_tool and spark_ratio > HAZARD_SPARK_RATIO_THRESH and m_stat == 0 and not has_eye_prot:
        hazard_reasons.append(f"Kivilcim/Ark (%{spark_ratio*100:.1f}) & Yuz Korumasiz")

    worker_area_ratio = ((p_ref[2] - p_ref[0]) * (p_ref[3] - p_ref[1])) / float(max(1, w_img * h_img))
    if confirmed_missing_ppe >= 2 and (has_tool or ("Insaat" in env_type and worker_area_ratio >= 0.035)):
        missing_names = [
            label
            for flag, label in ((head_missing, "Bas"), (vest_missing, "Govde"), (face_missing, "Yuz"), (hand_missing, "Eldiven"))
            if flag
        ]
        hazard_reasons.append(f"Coklu KKD Eksigi ({'+'.join(missing_names)})")

    is_hazard = len(hazard_reasons) > 0
    pos_summary = describe_worker_spatial_location(p_ref, w_img, h_img)

    if has_tool:
        interaction_summary = (
            f"Alet Aktif | Yuz Mes:{norm_face_dist:.2f} (Esik:{HAZARD_FACE_DIST_THRESH}) "
            f"| El Mes:{norm_hand_dist:.2f} (Esik:{HAZARD_HAND_DIST_THRESH})"
        )
    else:
        interaction_summary = "Aktif El Aleti Yok | Sadece Bolgesel KKD Kontrolu"

    if is_hazard:
        reason_summary = " + ".join(hazard_reasons)
    elif has_tool and norm_face_dist < HAZARD_FACE_DIST_THRESH and has_eye_prot:
        reason_summary = f"Alet Yuze Yakin ({norm_face_dist:.2f}) Ancak Yuz/Bas Korumasi Tam [Guvenli]"
    else:
        reason_summary = "Tum Aktif Calisma Bolgeleri ve Konumsal Mesafeler Guvenli"

    return {
        "tool_boxes": tool_boxes,
        "bare_hands": bare_hands,
        "gloves_boxes": gloves_boxes,
        "has_tool": has_tool,
        "has_gloves": has_gloves,
        "norm_face_dist": norm_face_dist,
        "norm_hand_dist": norm_hand_dist,
        "spark_ratio": spark_ratio,
        "confirmed_missing_ppe": confirmed_missing_ppe,
        "uncertain_count": uncertain_count,
        "is_hazard": is_hazard,
        "pos_summary": pos_summary,
        "interaction_summary": interaction_summary,
        "reason_summary": reason_summary,
    }


def _draw_dashboard_scene_overlays(
    display_scene: np.ndarray,
    scale: float,
    p_ref: Tuple[int, int, int, int],
    worker_banner: str,
    roi_items: Tuple[Tuple[Tuple[int, int, int, int], str, int, str], ...],
    h_rect: Tuple[int, int, int, int],
    h_stat: int,
    hazard_info: Dict
) -> None:
    def to_scaled(rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        return (int(rect[0] * scale), int(rect[1] * scale), int(rect[2] * scale), int(rect[3] * scale))

    occupied_labels: List[Tuple[int, int, int, int]] = []
    sp_x1, sp_y1, sp_x2, sp_y2 = to_scaled(p_ref)
    cv2.rectangle(display_scene, (sp_x1, sp_y1), (sp_x2, sp_y2), (190, 190, 190), 1, cv2.LINE_AA)
    cv2.putText(display_scene, worker_banner, (max(4, sp_x1 + 4), max(18, sp_y1 + 16)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (230, 230, 230), 1, cv2.LINE_AA)

    for rect_orig, prefix_num, stat_val, short_txt in roi_items:
        col = COL_GREEN if stat_val == 1 else (COL_RED if stat_val == 0 else COL_AMBER)
        draw_detailed_roi_box(
            display_scene, to_scaled(rect_orig), f"{prefix_num}: {short_txt}", col, occupied_labels
        )

    if hazard_info["has_tool"]:
        t_box = hazard_info["tool_boxes"][0]
        draw_detailed_roi_box(
            display_scene, to_scaled(t_box), "[4] EKIPMAN / ALET (Tools)", COL_CYAN, occupied_labels, fill_alpha=0.14
        )
        tc_orig = box_center(t_box)
        fc_orig = box_center(h_rect)
        tc_s = (int(tc_orig[0] * scale), int(tc_orig[1] * scale))
        fc_s = (int(fc_orig[0] * scale), int(fc_orig[1] * scale))

        if h_stat != -1:
            cv2.line(display_scene, tc_s, fc_s, (255, 80, 255), 2, cv2.LINE_AA)

        if hazard_info["has_gloves"]:
            g_box = min(hazard_info["gloves_boxes"], key=lambda b: euclidean_dist(tc_orig, box_center(b)))
            draw_detailed_roi_box(
                display_scene, to_scaled(g_box), "[5] EL: ELDIVENLI (Korumali)", COL_GREEN, occupied_labels, fill_alpha=0.14
            )
        elif hazard_info["bare_hands"]:
            closest_hand = min(hazard_info["bare_hands"], key=lambda b: euclidean_dist(tc_orig, box_center(b)))
            hc_orig = box_center(closest_hand)
            hc_s = (int(hc_orig[0] * scale), int(hc_orig[1] * scale))
            cv2.line(display_scene, tc_s, hc_s, (0, 165, 255), 2, cv2.LINE_AA)
            norm_hand_dist = hazard_info["norm_hand_dist"]
            hand_col = COL_RED if norm_hand_dist < HAZARD_HAND_DIST_THRESH else COL_AMBER
            draw_detailed_roi_box(
                display_scene, to_scaled(closest_hand),
                f"[5] EL: ELDIVENSIZ (Mesafe:{norm_hand_dist:.2f})",
                hand_col, occupied_labels, fill_alpha=0.18
            )

    draw_spatial_context_info_box(
        display_scene,
        hazard_info["pos_summary"],
        hazard_info["interaction_summary"],
        hazard_info["reason_summary"],
        hazard_info["is_hazard"]
    )


def _draw_right_metrics_panel(canvas: np.ndarray, rx: int, panel_y1: int, hazard_info: Dict) -> None:
    panel_y2 = 715
    is_hazard = hazard_info["is_hazard"]
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), (38, 38, 38), -1)
    border_col = COL_RED if is_hazard else COL_GREEN
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), border_col, 2)

    cv2.putText(canvas, "EKIPMAN KULLANIMI VE KONUMSAL TEHLIKE ANALIZI", (rx + 12, panel_y1 + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.46, COL_WHITE, 1, cv2.LINE_AA)

    metrics_lines = [
        f"Calisan Kadraj Konumu              : {hazard_info['pos_summary'][:28]}",
        f"Alet Kullanimi (Has_Tool)          : {'EVET (1.0)' if hazard_info['has_tool'] else 'HAYIR (0.0)'}",
        f"Alet - Bas/Yuz Normalize Mesafe    : {hazard_info['norm_face_dist']:.3f} (Kritik Esik < {HAZARD_FACE_DIST_THRESH})",
        f"Alet - Ciplak El Normalize Mesafe  : {hazard_info['norm_hand_dist']:.3f} (Kritik Esik < {HAZARD_HAND_DIST_THRESH})",
        f"HSV Parlama / Kivilcim Orani (V>240): %{hazard_info['spark_ratio']*100:.2f}",
        f"Kesin Eksik KKD / Belirsiz Bolge   : {hazard_info['confirmed_missing_ppe']}/4 Eksik | {hazard_info['uncertain_count']} Belirsiz",
        f"Gerekce: {hazard_info['reason_summary'][:48]}"
    ]

    ty = panel_y1 + 45
    for i, line in enumerate(metrics_lines):
        line_col = COL_AMBER if (i == 6 and is_hazard) else (225, 225, 225)
        cv2.putText(canvas, line, (rx + 12, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.39, line_col, 1, cv2.LINE_AA)
        ty += 20

    verdict_text = "KARAR: POTANSIYEL TEHLIKELI DURUM (1)" if is_hazard else "KARAR: ORTAMA UYGUN GUVENLI DURUM (0)"
    cv2.rectangle(canvas, (rx + 12, panel_y2 - 42), (rx + 453, panel_y2 - 10), border_col, -1)
    cv2.putText(canvas, verdict_text, (rx + 18, panel_y2 - 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_WHITE, 2, cv2.LINE_AA)


def build_dashboard_canvas(
    img_bgr: np.ndarray,
    boxes: List[Dict],
    scene_title: str,
    worker_idx: int = 0,
    show_overlays: bool = True
) -> Tuple[np.ndarray, int]:
    canvas_w, canvas_h = 1380, 760
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    h_img, w_img = img_bgr.shape[:2]
    target_w, target_h = 840, 660
    scale = min(target_w / float(w_img), target_h / float(h_img))
    new_w, new_h = int(w_img * scale), int(h_img * scale)
    display_scene = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    raw_persons = [tuple(b["coords"]) for b in boxes if b["class_name"] == "person"]
    ranked_persons = rank_and_filter_persons(raw_persons, boxes, w_img, h_img)
    num_workers = len(ranked_persons)
    active_idx = worker_idx % num_workers
    p_ref = ranked_persons[active_idx]

    local_by_cls = assign_objects_to_target_person(active_idx, ranked_persons, boxes)
    env_type = _infer_environment_type(local_by_cls)
    h_rect, h_unc, m_rect, m_unc, v_rect, v_unc = _resolve_worker_rois(local_by_cls, p_ref, w_img, h_img)

    h_crop, h_rect = _crop_safe_rect(img_bgr, h_rect, w_img, h_img)
    v_crop, v_rect = _crop_safe_rect(img_bgr, v_rect, w_img, h_img)
    m_crop, m_rect = _crop_safe_rect(img_bgr, m_rect, w_img, h_img)

    strip_h, h_stat, _, h_tag = evaluate_region_with_uncertainty(
        h_crop, "1. BAS KORUMASI (Baret/Baslik)", "helmet", h_unc
    )
    strip_v, v_stat, _, v_tag = evaluate_region_with_uncertainty(
        v_crop, "2. GOVDE KORUMASI (Yelek/Onluk)", "vest", v_unc
    )
    strip_m, m_stat, _, m_tag = evaluate_region_with_uncertainty(
        m_crop, "3. YUZ/GOZ KORUMASI (Maske/Gozluk)", "mask", m_unc
    )

    hazard_info = _assess_spatial_hazards(
        img_bgr, p_ref, local_by_cls, h_rect, h_stat, v_stat, m_stat, env_type, w_img, h_img
    )

    # EĞER KUTULAR GÖRÜNÜR MODDAYSA (show_overlays=True) SAHNE ÜZERİNE ÇİZ
    if show_overlays:
        worker_banner = f"CALISAN #{active_idx + 1}/{num_workers}"
        _draw_dashboard_scene_overlays(
            display_scene,
            scale,
            p_ref,
            worker_banner,
            (
                (h_rect, "[1] BAS", h_stat, h_tag),
                (v_rect, "[2] GOVDE", v_stat, v_tag),
                (m_rect, "[3] YUZ/GOZ", m_stat, m_tag),
            ),
            h_rect,
            h_stat,
            hazard_info
        )

    y_off = 55 + (target_h - new_h) // 2
    x_off = 20 + (target_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = display_scene

    mode_badge = "" if show_overlays else " [SAF ORIJINAL GORUNTU - B/H]"
    left_header = f"TEML ANALIZ PANELI | {env_type}{mode_badge} | {scene_title}"
    cv2.putText(canvas, left_header[:62], (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, COL_AMBER if not show_overlays else COL_WHITE, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Adimlar: [1.Orijinal | 2.CLAHE | 3.HSV Maske | 4.Kontur/Hull | 5.HOG]", (885, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, (180, 220, 255), 1, cv2.LINE_AA)

    rx, ry = 885, 50
    for s in (strip_h, strip_v, strip_m):
        sh, sw = s.shape[:2]
        canvas[ry:ry + sh, rx:rx + sw] = s
        ry += sh + 10

    _draw_right_metrics_panel(canvas, rx, ry + 4, hazard_info)

    cv2.putText(
        canvas,
        "KONTROLLER -> [N/P]:Gez | [B/H]:Kutulari Gizle/Ac | [R]:Yeni Set | [W]:Calisan | [X]:Sil | [O]:Dosya | [S]:Kaydet | [Q]:Cikis",
        (20, 742), cv2.FONT_HERSHEY_SIMPLEX, 0.41, (195, 195, 195), 1, cv2.LINE_AA
    )

    return canvas, num_workers


def select_external_image_dialog() -> Optional[str]:
    try:
        import tkinter as tk
        from tkinter import filedialog
        root = tk.Tk()
        root.withdraw()
        file_path = filedialog.askopenfilename(
            title="Analiz Edilecek Fotografi Secin",
            filetypes=[("Gorsel Dosyalari", "*.jpg *.jpeg *.png *.bmp")]
        )
        root.destroy()
        return file_path if file_path else None
    except Exception:
        return None


def sample_random_subset(pool: List[Dict], count: int) -> List[Dict]:
    if len(pool) <= count:
        shuffled = list(pool)
        random.shuffle(shuffled)
        return shuffled
    return random.sample(pool, count)


def run_interactive_demo(
    initial_image: Optional[str] = None,
    sample_count: int = 8,
    rebuild_pool: bool = False
):
    full_pool = prepare_cached_demo_pool(pool_size=26, force_rebuild=rebuild_pool)
    scenes = sample_random_subset(full_pool, sample_count)

    if initial_image:
        ext_path = Path(initial_image)
        ext_img = cv2.imread(str(ext_path))
        if ext_img is not None:
            resolved_boxes, clean_stem = resolve_scene_annotations(ext_path, ext_img)
            scenes.insert(0, {
                "image_file": str(ext_path),
                "stem": clean_stem,
                "boxes": resolved_boxes
            })

    if not scenes:
        print("Hata: Gösterilecek örnek görsel bulunamadı.")
        return

    idx = 0
    worker_idx = 0
    show_overlays = True
    win_name = "TEML - Cok Ortamli KKD ve Tehlike Analiz Istasyonu"
    cv2.namedWindow(win_name, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win_name, 1380, 760)

    while True:
        current = scenes[idx]
        img_path = Path(current["image_file"])
        if not img_path.is_absolute():
            img_path = DEMO_DIR / img_path

        img_bgr = cv2.imread(str(img_path))
        if img_bgr is None:
            break

        # Eğer kutular henüz çözülmediyse (None) anında çöz
        if current.get("boxes") is None:
            resolved_boxes, clean_stem = resolve_scene_annotations(img_path, img_bgr)
            current["boxes"] = resolved_boxes
            current["stem"] = clean_stem

        dashboard, num_workers = build_dashboard_canvas(
            img_bgr,
            current.get("boxes", []),
            scene_title=f"{current['stem']} ({idx + 1}/{len(scenes)} | Havuz:{len(full_pool)})",
            worker_idx=worker_idx,
            show_overlays=show_overlays
        )
        cv2.imshow(win_name, dashboard)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("n"), ord("N")):
            idx = (idx + 1) % len(scenes)
            worker_idx = 0
        elif key in (ord("p"), ord("P")):
            idx = (idx - 1) % len(scenes)
            worker_idx = 0
        elif key in (ord("w"), ord("W")):
            worker_idx = (worker_idx + 1) % max(1, num_workers)
        elif key in (ord("b"), ord("B"), ord("h"), ord("H"), 32):
            # B, H veya SPACE tuşu ile tüm kutuları gizle / geri getir
            show_overlays = not show_overlays
        elif key in (ord("r"), ord("R")):
            scenes = sample_random_subset(full_pool, sample_count)
            idx = 0
            worker_idx = 0
            print(f"Havuzdan yeni rastgele {len(scenes)} sahne seçildi.")
        elif key in (ord("x"), ord("X")):
            removed = scenes.pop(idx)
            full_pool = [s for s in full_pool if s["stem"] != removed["stem"]]
            raw_rem = Path(removed["image_file"])
            rem_path = raw_rem if raw_rem.is_absolute() else (DEMO_DIR / raw_rem)
            if rem_path.exists() and rem_path.resolve().is_relative_to(DEMO_DIR.resolve()):
                rem_path.unlink()
            with open(SCENES_META_PATH, "w", encoding="utf-8") as f:
                json.dump(full_pool, f, indent=2)
            print(f"'{removed['stem']}' havuzdan kalıcı olarak silindi. Kalan havuz: {len(full_pool)}")
            if not scenes and full_pool:
                scenes = sample_random_subset(full_pool, sample_count)
            if not scenes:
                break
            idx = idx % len(scenes)
            worker_idx = 0
        elif key in (ord("s"), ord("S")):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            save_file = RESULTS_DIR / f"demo_screenshot_{current['stem']}_w{worker_idx+1}.png"
            cv2.imwrite(str(save_file), dashboard)
            print(f"Demo ekran görüntüsü kaydedildi -> {save_file}")
        elif key in (ord("o"), ord("O")):
            chosen = select_external_image_dialog()
            if chosen:
                c_path = Path(chosen)
                c_img = cv2.imread(str(c_path))
                if c_img is not None:
                    r_boxes, c_stem = resolve_scene_annotations(c_path, c_img)
                    scenes.append({
                        "image_file": chosen,
                        "stem": c_stem,
                        "boxes": r_boxes
                    })
                    idx = len(scenes) - 1
                    worker_idx = 0

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TEML Çok Ortamlı Canlı Jüri Sunum ve Demo Arayüzü")
    parser.add_argument("--image", type=str, default=None, help="Doğrudan tek bir harici fotoğraf ile başlatmak için yol")
    parser.add_argument("--count", type=int, default=8, help="Her açılışta havuzdan rastgele seçilecek sahne sayısı")
    parser.add_argument("--rebuild-pool", action="store_true", help="26 sahnelik endüstriyel demo havuzunu baştan oluşturur")
    args = parser.parse_args()

    run_interactive_demo(
        initial_image=args.image,
        sample_count=args.count,
        rebuild_pool=args.rebuild_pool
    )