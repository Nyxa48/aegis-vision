import argparse
import json
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple, Optional

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import cv2
import numpy as np

from configs.params import SH17_DIR, RESULTS_DIR
from src.data_loader import SH17DataLoader
from src.hsv_contour import create_combined_ppe_mask, extract_hsv_contour_features
from src.hog_models import predict_single_patch
from src.haar_detector import HaarCascadeAnalyzer
from src.hazard_analyzer import box_center, euclidean_dist, compute_spark_brightness_ratio, is_inside_or_near

DEMO_DIR = ROOT_DIR / "demo_images"
SCENES_META_PATH = DEMO_DIR / "demo_scenes.json"

# Renk Sabitleri (BGR)
COL_GREEN = (40, 215, 40)     # 1: Korumalı / Ekipman Var
COL_RED = (45, 55, 240)       # 0: Korumasız / Ekipman Eksik
COL_AMBER = (0, 185, 255)     # -1: Belirsiz / Kafa Dönük / Kadraj Dışı
COL_CYAN = (255, 210, 0)      # Alet / Ekipman (Tools)
COL_WHITE = (245, 245, 245)


def draw_hog_orientations(gray_img: np.ndarray, cell_size: int = 8) -> np.ndarray:
    h, w = gray_img.shape
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)

    canvas = cv2.cvtColor((gray_img * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    max_mag = float(np.max(mag)) + 1e-5

    for y in range(0, h, cell_size):
        for x in range(0, w, cell_size):
            cell_m = mag[y:y + cell_size, x:x + cell_size]
            cell_a = ang[y:y + cell_size, x:x + cell_size]
            mean_m = float(np.mean(cell_m)) / max_mag
            if mean_m < 0.08:
                continue

            dom_ang = float(np.mean(cell_a)) + (np.pi / 2.0)
            cx, cy = x + cell_size // 2, y + cell_size // 2
            length = max(2.0, min(cell_size * 0.48, mean_m * cell_size * 1.4))
            dx = int(np.cos(dom_ang) * length)
            dy = int(np.sin(dom_ang) * length)
            cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 255, 255), 1, cv2.LINE_AA)
    return canvas


def draw_detailed_roi_box(
    canvas_img: np.ndarray,
    rect_scaled: Tuple[int, int, int, int],
    tag_title: str,
    color: Tuple[int, int, int],
    fill_alpha: float = 0.16
) -> None:
    """
    Ekran çözünürlüğündeki görüntü üzerine:
    1) Yarı saydam bölge dolgusu (nerenin kırpıldığını net gösterir)
    2) İnce dış çerçeve + kalın L-köşe işaretleyicileri
    3) Merkez artı (+) hedef noktası
    4) Okunaklı arka planlı üst bilgi etiketi çizer.
    """
    h_c, w_c = canvas_img.shape[:2]
    x1, y1, x2, y2 = rect_scaled
    x1, y1 = max(2, x1), max(2, y1)
    x2, y2 = min(w_c - 2, x2), min(h_c - 2, y2)
    if x2 <= x1 + 4 or y2 <= y1 + 4:
        return

    # 1. Yarı saydam iç dolgu
    roi = canvas_img[y1:y2, x1:x2]
    overlay = np.full_like(roi, color, dtype=np.uint8)
    cv2.addWeighted(overlay, fill_alpha, roi, 1.0 - fill_alpha, 0, roi)

    # 2. Dış çerçeve ve kalın L-köşeler
    cv2.rectangle(canvas_img, (x1, y1), (x2, y2), color, 1, cv2.LINE_AA)
    bw, bh = x2 - x1, y2 - y1
    corner_len = max(8, min(22, int(min(bw, bh) * 0.28)))
    t = 3
    # Sol-Üst
    cv2.line(canvas_img, (x1, y1), (x1 + corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x1, y1), (x1, y1 + corner_len), color, t, cv2.LINE_AA)
    # Sağ-Üst
    cv2.line(canvas_img, (x2, y1), (x2 - corner_len, y1), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y1), (x2, y1 + corner_len), color, t, cv2.LINE_AA)
    # Sol-Alt
    cv2.line(canvas_img, (x1, y2), (x1 + corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x1, y2), (x1, y2 - corner_len), color, t, cv2.LINE_AA)
    # Sağ-Alt
    cv2.line(canvas_img, (x2, y2), (x2 - corner_len, y2), color, t, cv2.LINE_AA)
    cv2.line(canvas_img, (x2, y2), (x2, y2 - corner_len), color, t, cv2.LINE_AA)

    # 3. Merkez artı (+) işareti
    cx, cy = (x1 + x2) // 2, (y1 + y2) // 2
    cv2.line(canvas_img, (cx - 5, cy), (cx + 5, cy), color, 1, cv2.LINE_AA)
    cv2.line(canvas_img, (cx, cy - 5), (cx, cy + 5), color, 1, cv2.LINE_AA)

    # 4. Okunaklı Etiket Bandı
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.44
    (tw, th), _ = cv2.getTextSize(tag_title, font, font_scale, 1)
    lbl_y1 = y1 - th - 10 if y1 - th - 12 > 5 else y1 + 2
    lbl_y2 = lbl_y1 + th + 8
    lbl_x1 = x1
    lbl_x2 = min(w_c - 2, x1 + tw + 10)

    cv2.rectangle(canvas_img, (lbl_x1, lbl_y1), (lbl_x2, lbl_y2), (20, 20, 20), -1)
    cv2.rectangle(canvas_img, (lbl_x1, lbl_y1), (lbl_x2, lbl_y2), color, 1, cv2.LINE_AA)
    cv2.putText(canvas_img, tag_title, (lbl_x1 + 5, lbl_y2 - 5), font, font_scale, COL_WHITE, 1, cv2.LINE_AA)


def prepare_cached_demo_scenes(max_scenes: int = 6) -> List[Dict]:
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if SCENES_META_PATH.exists():
        with open(SCENES_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    if not (SH17_DIR / "val_files.txt").exists():
        return []

    print("SH17 test kümesinden çok ortamlı demo sahneleri seçiliyor...")
    loader = SH17DataLoader(SH17_DIR)
    stems = loader.load_split_stems("val_files.txt")
    selected_scenes = []

    for stem in stems:
        if len(selected_scenes) >= max_scenes:
            break
        img_path = loader._find_image_path(stem)
        if img_path is None:
            continue
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = loader._parse_annotations(stem, w, h, min_box_size=22)
        cls_names = {b.class_name for b in boxes}

        has_ppe = ("helmet" in cls_names) or ("safety-vest" in cls_names) or ("medical-suit" in cls_names)
        if "person" in cls_names and "tools" in cls_names and has_ppe:
            dest_name = f"scene_{len(selected_scenes) + 1}_{stem}{img_path.suffix}"
            dest_path = DEMO_DIR / dest_name
            shutil.copy2(img_path, dest_path)

            box_list = [
                {
                    "class_name": b.class_name,
                    "coords": [int(b.xmin), int(b.ymin), int(b.xmax), int(b.ymax)]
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

    return selected_scenes


def evaluate_region_with_uncertainty(
    patch_bgr: Optional[np.ndarray],
    title_prefix: str,
    task_name: str,
    uncertainty_reason: Optional[str] = None
) -> Tuple[np.ndarray, int, float, str]:
    """
    Bölgeyi değerlendirir ve 3 durumdan birini döndürür:
      1 : KORUMALI (Yeşil)
      0 : KORUMASIZ (Kırmızı)
     -1 : BELİRSİZ / GÖRÜNMÜYOR (Kehribar Sarısı - Kafa dönük, kadraj dışı veya düşük güven)
    """
    if patch_bgr is None or patch_bgr.size == 0 or uncertainty_reason is not None:
        reason = uncertainty_reason or "Bolge Kadraj Disi"
        blank_tile = np.zeros((72, 72, 3), dtype=np.uint8)
        blank_tile[:] = (32, 32, 32)
        cv2.line(blank_tile, (12, 12), (60, 60), COL_AMBER, 2, cv2.LINE_AA)
        cv2.line(blank_tile, (60, 12), (12, 60), COL_AMBER, 2, cv2.LINE_AA)

        if patch_bgr is not None and patch_bgr.size > 0:
            first_tile = cv2.resize(patch_bgr, (72, 72))
        else:
            first_tile = blank_tile.copy()

        strip = np.hstack([first_tile, blank_tile, blank_tile, blank_tile, blank_tile])
        header = np.zeros((42, strip.shape[1], 3), dtype=np.uint8)
        header[:] = (35, 35, 35)
        cv2.putText(header, f"{title_prefix}: BELIRSIZ (-1)", (8, 17),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, COL_AMBER, 1, cv2.LINE_AA)
        cv2.putText(header, f"Neden: {reason} (Analiz disi tutuldu)", (8, 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.39, (215, 215, 215), 1, cv2.LINE_AA)
        return np.vstack([header, strip]), -1, 0.0, f"BELIRSIZ ({reason})"

    orig = cv2.resize(patch_bgr, (64, 64))
    pred, prob = predict_single_patch(orig, task_name=task_name)

    gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    clahe_bgr = cv2.cvtColor(clahe, cv2.COLOR_GRAY2BGR)

    blurred = cv2.GaussianBlur(orig, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = create_combined_ppe_mask(hsv)
    mask_bgr = cv2.cvtColor(mask, cv2.COLOR_GRAY2BGR)

    cnt_vis = orig.copy()
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        cnt = max(contours, key=cv2.contourArea)
        hull = cv2.convexHull(cnt)
        cv2.drawContours(cnt_vis, [hull], -1, (0, 0, 255), 1)
        cv2.drawContours(cnt_vis, [cnt], -1, (0, 255, 0), 2)

    hog_vis = draw_hog_orientations(clahe, cell_size=8)
    feats = extract_hsv_contour_features(orig)
    mean_val = feats[8]  # 0.0 - 1.0 parlaklık

    # Karanlık silüet veya SVM kararsız sınır bölgesi (%38 - %62) kontrolü
    status = pred
    short_tag = f"{'VAR' if pred == 1 else 'YOK'} (%{prob*100:.0f})"
    status_str = f"KORUMALI (1) | SVM Guven: %{prob*100:.1f}" if pred == 1 else f"KORUMASIZ (0) | SVM Guven: %{prob*100:.1f}"
    status_col = COL_GREEN if pred == 1 else COL_RED

    if mean_val < 0.14 and task_name == "mask":
        status = -1
        status_str = "BELIRSIZ (-1) | Ters Isik / Siluet"
        short_tag = "BELIRSIZ (Siluet)"
        status_col = COL_AMBER
    elif 0.38 <= prob <= 0.62:
        status = -1
        status_str = f"BELIRSIZ (-1) | Sinir Skor: %{prob*100:.1f}"
        short_tag = f"BELIRSIZ (%{prob*100:.0f})"
        status_col = COL_AMBER

    tiles = [cv2.resize(t, (72, 72)) for t in (orig, clahe_bgr, mask_bgr, cnt_vis, hog_vis)]
    strip = np.hstack(tiles)

    header = np.zeros((42, strip.shape[1], 3), dtype=np.uint8)
    header[:] = (35, 35, 35)
    cv2.putText(header, f"{title_prefix}: {status_str}", (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.42, status_col, 1, cv2.LINE_AA)
    cv2.putText(header, f"Solidity: {feats[4]:.2f} | Circ: {feats[5]:.2f} | HSV Oran: %{feats[6]*100:.1f}", (8, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.39, (210, 210, 210), 1, cv2.LINE_AA)

    return np.vstack([header, strip]), status, prob, short_tag


def rank_persons_by_completeness(
    all_persons: List[Tuple[int, int, int, int]], boxes: List[Dict]
) -> List[Tuple[int, int, int, int]]:
    """
    Fotoğrafta birden fazla çalışan varsa; kafa, yelek, yüz ve alet kutuları
    kadraj içinde en tam olan çalışanı ilk sıraya koyar.
    """
    scored = []
    for p_box in all_persons:
        area = (p_box[2] - p_box[0]) * (p_box[3] - p_box[1])
        part_score = 0
        for b in boxes:
            if b["class_name"] == "person":
                continue
            if is_inside_or_near(p_box, tuple(b["coords"])):
                if b["class_name"] in ("helmet", "safety-vest", "medical-suit", "safety-suit", "tools"):
                    part_score += 3
                elif b["class_name"] in ("head", "face", "face-mask-medical", "face-guard", "glasses"):
                    part_score += 2
        scored.append((part_score, area, p_box))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [item[2] for item in scored]


def build_dashboard_canvas(
    img_bgr: np.ndarray, boxes: List[Dict], scene_title: str, worker_idx: int = 0
) -> Tuple[np.ndarray, int]:
    canvas_w, canvas_h = 1380, 760
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    h_img, w_img = img_bgr.shape[:2]

    # Önce görüntüyü ekran boyutuna (840x660) ölçekle (Çizimler bu net görüntüye yapılacak!)
    target_w, target_h = 840, 660
    scale = min(target_w / float(w_img), target_h / float(h_img))
    new_w, new_h = int(w_img * scale), int(h_img * scale)
    display_scene = cv2.resize(img_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)

    def to_scaled(rect: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
        return (
            int(rect[0] * scale),
            int(rect[1] * scale),
            int(rect[2] * scale),
            int(rect[3] * scale)
        )

    h_uncertain_reason = None
    v_uncertain_reason = None
    m_uncertain_reason = None
    num_workers = 1

    if not boxes:
        haar = HaarCascadeAnalyzer()
        rois = haar.extract_candidate_rois_from_raw_image(img_bgr)[0]
        faces_found = haar.detect_faces(img_bgr)
        h_rect = rois["head_helmet_box"]
        m_rect = rois["face_box"]
        v_rect = rois["torso_vest_box"]
        p_ref = (min(h_rect[0], v_rect[0]), h_rect[1], max(h_rect[2], v_rect[2]), v_rect[3])
        if not faces_found:
            m_uncertain_reason = "Yuz Tespit Edilemedi / Donuk"
        tool_boxes, bare_hands, gloves_boxes, eye_boxes = [], [], [], []
        env_type = "Harici Gorsel (Haar + Geometrik ROI)"
    else:
        raw_persons = [tuple(b["coords"]) for b in boxes if b["class_name"] == "person"]
        ranked_persons = rank_persons_by_completeness(raw_persons, boxes) if raw_persons else [(0, 0, w_img, h_img)]
        num_workers = len(ranked_persons)
        p_ref = ranked_persons[worker_idx % num_workers]

        px1, py1, px2, py2 = p_ref
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)

        local_by_cls: Dict[str, List[Tuple[int, int, int, int]]] = {}
        for b in boxes:
            c_name = b["class_name"]
            coords = tuple(b["coords"])
            if is_inside_or_near(p_ref, coords):
                local_by_cls.setdefault(c_name, []).append(coords)

        if "medical-suit" in local_by_cls:
            env_type = "Laboratuvar / Temiz Oda Ortami"
        elif "helmet" in local_by_cls or "safety-vest" in local_by_cls:
            env_type = "Insaat / Endustriyel Uretim Ortami"
        else:
            env_type = "Atolye / Saha Calisma Ortami"

        # 1. BAŞ KORUMASI KUTUSU VE BELİRSİZLİK KONTROLÜ
        if "helmet" in local_by_cls:
            h_rect = local_by_cls["helmet"][0]
        elif "head" in local_by_cls:
            h_rect = local_by_cls["head"][0]
        else:
            # Kadrajda ne helmet ne head var -> Kafa kadraj dışı!
            h_rect = (int(px1 + 0.25 * pw), py1, int(px2 - 0.25 * pw), int(py1 + 0.18 * ph))
            h_uncertain_reason = "Kafa Kadraj Disi / Gorunmuyor"

        # 2. GÖVDE KORUMASI KUTUSU
        if "safety-vest" in local_by_cls:
            v_rect = local_by_cls["safety-vest"][0]
        elif "safety-suit" in local_by_cls:
            v_rect = local_by_cls["safety-suit"][0]
        elif "medical-suit" in local_by_cls:
            v_rect = local_by_cls["medical-suit"][0]
        else:
            v_rect = (int(px1 + 0.18 * pw), int(py1 + 0.22 * ph), int(px2 - 0.18 * pw), int(py1 + 0.65 * ph))

        # 3. YÜZ VE GÖZ KORUMASI KUTUSU VE KAFA DÖNÜKLÜK KONTROLÜ
        if "face-mask-medical" in local_by_cls:
            m_rect = local_by_cls["face-mask-medical"][0]
        elif "face-guard" in local_by_cls:
            m_rect = local_by_cls["face-guard"][0]
        elif "glasses" in local_by_cls:
            m_rect = local_by_cls["glasses"][0]
        elif "face" in local_by_cls:
            m_rect = local_by_cls["face"][0]
        else:
            # Kafa var ama yüz/göz/maske etiketi hiç yok -> İşçinin arkası dönük veya yüzü kapalı!
            hx1, hy1, hx2, hy2 = h_rect
            m_rect = (hx1, int(hy1 + (hy2 - hy1) * 0.35), hx2, hy2)
            if h_uncertain_reason is not None:
                m_uncertain_reason = "Kafa/Yuz Kadraj Disi"
            else:
                m_uncertain_reason = "Kafa Donuk / Yuz Gorunmuyor"

        tool_boxes = local_by_cls.get("tools", [])
        bare_hands = local_by_cls.get("hands", [])
        gloves_boxes = local_by_cls.get("gloves", [])
        eye_boxes = local_by_cls.get("glasses", []) + local_by_cls.get("face-guard", [])

    def safe_crop(rect):
        x1, y1, x2, y2 = rect
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, max(x1 + 12, x2)), min(h_img, max(y1 + 12, y2))
        return img_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    h_crop, h_rect = safe_crop(h_rect)
    v_crop, v_rect = safe_crop(v_rect)
    m_crop, m_rect = safe_crop(m_rect)

    strip_h, h_stat, h_prob, h_tag = evaluate_region_with_uncertainty(
        h_crop, "1. BAS KORUMASI (Baret/Baslik)", "helmet", h_uncertain_reason
    )
    strip_v, v_stat, v_prob, v_tag = evaluate_region_with_uncertainty(
        v_crop, "2. GOVDE KORUMASI (Yelek/Tulum/Onluk)", "vest", v_uncertain_reason
    )
    strip_m, m_stat, m_prob, m_tag = evaluate_region_with_uncertainty(
        m_crop, "3. YUZ/GOZ KORUMASI (Maske/Gozluk)", "mask", m_uncertain_reason
    )

    # Seçili çalışanın dış çerçevesini çiz (Hangi çalışanın incelendiğini net gösterir)
    sp_x1, sp_y1, sp_x2, sp_y2 = to_scaled(p_ref)
    cv2.rectangle(display_scene, (sp_x1, sp_y1), (sp_x2, sp_y2), (200, 200, 200), 1, cv2.LINE_AA)
    cv2.putText(
        display_scene,
        f"AKTIF CALISAN #{ (worker_idx % num_workers) + 1 }/{num_workers}",
        (max(4, sp_x1), max(16, sp_y1 - 4)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA
    )

    # 3 Bölge Kutusunu Doğrudan Ekran Çözünürlüğünde Detaylı Çiz
    for rect_orig, prefix_num, stat_val, short_txt in [
        (h_rect, "[1] BAS", h_stat, h_tag),
        (v_rect, "[2] GOVDE", v_stat, v_tag),
        (m_rect, "[3] YUZ/GOZ", m_stat, m_tag)
    ]:
        col = COL_GREEN if stat_val == 1 else (COL_RED if stat_val == 0 else COL_AMBER)
        draw_detailed_roi_box(display_scene, to_scaled(rect_orig), f"{prefix_num}: {short_txt}", col)

    # Alet (Tools) ve Mesafe Çizgileri
    has_tool = len(tool_boxes) > 0
    norm_face_dist = 1.0
    norm_hand_dist = 1.0
    spark_ratio = 0.0
    tool_area_ratio = 0.0
    p_diag = float(np.sqrt((p_ref[2] - p_ref[0]) ** 2 + (p_ref[3] - p_ref[1]) ** 2))

    if has_tool:
        t_box = tool_boxes[0]
        draw_detailed_roi_box(display_scene, to_scaled(t_box), "[4] EKIPMAN / ALET (Tools)", COL_CYAN, fill_alpha=0.14)

        tc_orig = box_center(t_box)
        fc_orig = box_center(h_rect)
        tc_s = (int(tc_orig[0] * scale), int(tc_orig[1] * scale))
        fc_s = (int(fc_orig[0] * scale), int(fc_orig[1] * scale))

        if h_stat != -1:
            cv2.line(display_scene, tc_s, fc_s, (255, 80, 255), 2, cv2.LINE_AA)
            norm_face_dist = min(1.0, euclidean_dist(tc_orig, fc_orig) / max(1.0, p_diag))

        if bare_hands:
            hc_orig = box_center(bare_hands[0])
            hc_s = (int(hc_orig[0] * scale), int(hc_orig[1] * scale))
            cv2.line(display_scene, tc_s, hc_s, (0, 165, 255), 2, cv2.LINE_AA)
            norm_hand_dist = min(1.0, euclidean_dist(tc_orig, hc_orig) / max(1.0, p_diag))

        spark_ratio = compute_spark_brightness_ratio(img_bgr, t_box)
        t_area = (t_box[2] - t_box[0]) * (t_box[3] - t_box[1])
        p_area = max(1, (p_ref[2] - p_ref[0]) * (p_ref[3] - p_ref[1]))
        tool_area_ratio = min(1.0, float(t_area) / float(p_area))

    has_gloves = len(gloves_boxes) > 0
    has_eye_prot = len(eye_boxes) > 0 or (m_stat == 1)
    is_lab_env = "Laboratuvar" in env_type

    # Sadece kesin olarak KORUMASIZ (0) olduğu görünen bölgeleri eksik say (BELİRSİZ -1 olanları cezalandırma!)
    head_missing = 1 if (h_stat == 0 and not is_lab_env) else 0
    vest_missing = 1 if (v_stat == 0) else 0
    face_missing = 1 if (m_stat == 0 and not len(eye_boxes) > 0) else 0
    hand_missing = 1 if (has_tool and len(bare_hands) > 0 and not has_gloves) else 0

    confirmed_missing_ppe = head_missing + vest_missing + face_missing + hand_missing
    uncertain_count = sum(1 for s in (h_stat, v_stat, m_stat) if s == -1)

    is_hazard = (
        (has_tool and norm_hand_dist < 0.28 and not has_gloves)
        or (has_tool and norm_face_dist < 0.35 and m_stat == 0 and not has_eye_prot)
        or (has_tool and spark_ratio > 0.05 and m_stat == 0 and not has_eye_prot)
        or (confirmed_missing_ppe >= 2)
    )

    y_off = 55 + (target_h - new_h) // 2
    x_off = 20 + (target_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = display_scene

    cv2.putText(canvas, f"TEML BOLGESEL KKD ANALIZ PANELI | {env_type} ({scene_title})", (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.58, COL_WHITE, 2, cv2.LINE_AA)
    cv2.putText(canvas, "Adimlar: [1.Orijinal | 2.CLAHE | 3.HSV Maske | 4.Kontur/Hull | 5.HOG]", (885, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 255), 1, cv2.LINE_AA)

    rx, ry = 885, 50
    for s in (strip_h, strip_v, strip_m):
        sh, sw = s.shape[:2]
        canvas[ry:ry + sh, rx:rx + sw] = s
        ry += sh + 12

    panel_y1, panel_y2 = ry + 5, 715
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), (38, 38, 38), -1)
    border_col = COL_RED if is_hazard else COL_GREEN
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), border_col, 2)

    cv2.putText(canvas, "EKIPMAN KULLANIMI VE POTANSIYEL TEHLIKE ANALIZI", (rx + 12, panel_y1 + 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.48, COL_WHITE, 1, cv2.LINE_AA)

    metrics_lines = [
        f"Alet / Ekipman Kullanimi (Has_Tool): {'EVET (1.0)' if has_tool else 'HAYIR (0.0)'}",
        f"Alet - Bas/Yuz Normalize Mesafe    : {norm_face_dist:.3f}",
        f"Alet - Ciplak El Normalize Mesafe  : {norm_hand_dist:.3f}",
        f"HSV Parlama / Kivilcim Orani (V>240): %{spark_ratio*100:.2f}",
        f"Kesin Eksik KKD Bolge Sayisi       : {confirmed_missing_ppe} / 4",
        f"Belirsiz / Gorunmeyen Bolge Sayisi : {uncertain_count} Bolge (Kafa Donuk/Kadraj)"
    ]

    ty = panel_y1 + 52
    for line in metrics_lines:
        cv2.putText(canvas, line, (rx + 14, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (225, 225, 225), 1, cv2.LINE_AA)
        ty += 23

    verdict_text = "KARAR: POTANSIYEL TEHLIKELI DURUM (1)" if is_hazard else "KARAR: ORTAMA UYGUN GUVENLI DURUM (0)"
    cv2.rectangle(canvas, (rx + 12, panel_y2 - 46), (rx + 453, panel_y2 - 12), border_col, -1)
    cv2.putText(canvas, verdict_text, (rx + 18, panel_y2 - 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.49, COL_WHITE, 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "KONTROLLER -> [N/P]: Sahne Degistir | [W]: Calisan Degistir | [O]: Fotograf Sec | [S]: Kaydet | [Q]: Cikis",
        (20, 742), cv2.FONT_HERSHEY_SIMPLEX, 0.47, (190, 190, 190), 1, cv2.LINE_AA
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


def run_interactive_demo(initial_image: Optional[str] = None):
    scenes = prepare_cached_demo_scenes(max_scenes=6)

    if initial_image:
        scenes.insert(0, {
            "image_file": initial_image,
            "stem": Path(initial_image).stem,
            "boxes": []
        })

    if not scenes:
        print("Hata: Gösterilecek örnek görsel bulunamadı.")
        return

    idx = 0
    worker_idx = 0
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

        dashboard, num_workers = build_dashboard_canvas(
            img_bgr,
            current.get("boxes", []),
            scene_title=f"{current['stem']} ({idx + 1}/{len(scenes)})",
            worker_idx=worker_idx
        )
        cv2.imshow(win_name, dashboard)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("n"), ord("N"), 83):
            idx = (idx + 1) % len(scenes)
            worker_idx = 0
        elif key in (ord("p"), ord("P"), 81):
            idx = (idx - 1) % len(scenes)
            worker_idx = 0
        elif key in (ord("w"), ord("W")):
            worker_idx = (worker_idx + 1) % max(1, num_workers)
        elif key in (ord("s"), ord("S")):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            save_file = RESULTS_DIR / f"demo_screenshot_{current['stem']}_w{worker_idx+1}.png"
            cv2.imwrite(str(save_file), dashboard)
            print(f"Demo ekran görüntüsü kaydedildi -> {save_file}")
        elif key in (ord("o"), ord("O")):
            chosen = select_external_image_dialog()
            if chosen:
                scenes.append({
                    "image_file": chosen,
                    "stem": Path(chosen).stem,
                    "boxes": []
                })
                idx = len(scenes) - 1
                worker_idx = 0

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TEML Çok Ortamlı Canlı Jüri Sunum ve Demo Arayüzü")
    parser.add_argument("--image", type=str, default=None, help="Doğrudan tek bir harici fotoğraf ile başlatmak için yol")
    args = parser.parse_args()
    run_interactive_demo(initial_image=args.image)