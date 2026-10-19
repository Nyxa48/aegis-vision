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


def prepare_cached_demo_scenes(max_scenes: int = 6) -> List[Dict]:
    """
    SH17 test kümesinden gerçek baret (helmet), yelek (safety-vest) ve alet (tools)
    içeren endüstriyel/şantiye sahnelerini seçer.
    """
    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    if SCENES_META_PATH.exists():
        with open(SCENES_META_PATH, "r", encoding="utf-8") as f:
            return json.load(f)

    if not (SH17_DIR / "val_files.txt").exists():
        return []

    print("SH17 test kümesinden doğrulanmış (XML) demo sahneleri hazırlanıyor...")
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
        boxes = loader._parse_annotations(stem, w, h, min_box_size=20)
        cls_names = {b.class_name for b in boxes}

        # Gerçek baret veya yelek + alet + insan içeren endüstriyel sahneleri önceliklendir
        has_ppe = ("helmet" in cls_names) or ("safety-vest" in cls_names)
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

    print(f"{len(selected_scenes)} adet doğrulanmış sahne '{DEMO_DIR}' klasörüne kaydedildi.")
    return selected_scenes


def extract_patch_visual_strip(patch_bgr: np.ndarray, title_prefix: str, task_name: str) -> Tuple[np.ndarray, int, float, np.ndarray]:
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

    tiles = [cv2.resize(t, (72, 72)) for t in (orig, clahe_bgr, mask_bgr, cnt_vis, hog_vis)]
    strip = np.hstack(tiles)

    header = np.zeros((42, strip.shape[1], 3), dtype=np.uint8)
    header[:] = (35, 35, 35)
    status_str = "TAKILI (1)" if pred == 1 else "EKSIK (0)"
    status_col = (40, 220, 40) if pred == 1 else (40, 60, 240)

    cv2.putText(header, f"{title_prefix}: {status_str} | SVM Guven: %{prob*100:.1f}", (8, 17),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, status_col, 1, cv2.LINE_AA)
    cv2.putText(header, f"Solidity: {feats[4]:.2f} | Circ: {feats[5]:.2f} | HSV Oran: %{feats[6]*100:.1f}", (8, 35),
                cv2.FONT_HERSHEY_SIMPLEX, 0.40, (210, 210, 210), 1, cv2.LINE_AA)

    return np.vstack([header, strip]), pred, prob, feats


def build_dashboard_canvas(img_bgr: np.ndarray, boxes: List[Dict], scene_title: str) -> np.ndarray:
    canvas_w, canvas_h = 1380, 760
    canvas = np.zeros((canvas_h, canvas_w, 3), dtype=np.uint8)
    canvas[:] = (24, 24, 24)

    annotated = img_bgr.copy()
    h_img, w_img = annotated.shape[:2]

    # Harici (etiketsiz) fotoğraf yüklendiyse Haar + Geometrik Oran ile 3 ayrı bölgeyi bul
    if not boxes:
        haar = HaarCascadeAnalyzer()
        rois = haar.extract_candidate_rois_from_raw_image(img_bgr)[0]
        h_rect = rois["head_helmet_box"]
        m_rect = rois["face_box"]
        v_rect = rois["torso_vest_box"]
        p_ref = (min(h_rect[0], v_rect[0]), h_rect[1], max(h_rect[2], v_rect[2]), v_rect[3])
        tool_boxes, bare_hands, gloves_boxes, eye_boxes = [], [], [], []
    else:
        # Etiketli SH17 sahnesinde en büyük işçiyi (person) seç ve SADECE o işçiye ait bölgeleri al
        all_persons = [tuple(b["coords"]) for b in boxes if b["class_name"] == "person"]
        if all_persons:
            p_ref = max(all_persons, key=lambda r: (r[2] - r[0]) * (r[3] - r[1]))
        else:
            p_ref = (0, 0, w_img, h_img)

        px1, py1, px2, py2 = p_ref
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)

        local_by_cls: Dict[str, List[Tuple[int, int, int, int]]] = {}
        for b in boxes:
            c_name = b["class_name"]
            coords = tuple(b["coords"])
            if is_inside_or_near(p_ref, coords):
                local_by_cls.setdefault(c_name, []).append(coords)

        # 1. BARET KUTUSU: Önce 'helmet', yoksa 'head', yoksa işçinin üst %22 kafa bölgesi
        if "helmet" in local_by_cls:
            h_rect = local_by_cls["helmet"][0]
        elif "head" in local_by_cls:
            h_rect = local_by_cls["head"][0]
        else:
            h_rect = (int(px1 + 0.25 * pw), py1, int(px2 - 0.25 * pw), int(py1 + 0.22 * ph))

        # 2. YELEK KUTUSU: Önce 'safety-vest', yoksa işçinin GÖĞÜS/GÖVDE bölgesi (%22 - %65 dikey aralık)
        if "safety-vest" in local_by_cls:
            v_rect = local_by_cls["safety-vest"][0]
        else:
            v_rect = (int(px1 + 0.15 * pw), int(py1 + 0.22 * ph), int(px2 - 0.15 * pw), int(py1 + 0.65 * ph))

        # 3. MASKE / YÜZ KUTUSU: Önce 'face-mask-medical'/'face-guard', yoksa 'face', yoksa kafa alt yarısı
        if "face-mask-medical" in local_by_cls:
            m_rect = local_by_cls["face-mask-medical"][0]
        elif "face-guard" in local_by_cls:
            m_rect = local_by_cls["face-guard"][0]
        elif "face" in local_by_cls:
            m_rect = local_by_cls["face"][0]
        else:
            hx1, hy1, hx2, hy2 = h_rect
            m_rect = (hx1, int(hy1 + (hy2 - hy1) * 0.35), hx2, hy2)

        tool_boxes = local_by_cls.get("tools", [])
        bare_hands = local_by_cls.get("hands", [])
        gloves_boxes = local_by_cls.get("gloves", [])
        eye_boxes = local_by_cls.get("glasses", []) + local_by_cls.get("face-guard", [])

    def safe_crop(rect):
        x1, y1, x2, y2 = rect
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w_img, max(x1 + 10, x2)), min(h_img, max(y1 + 10, y2))
        return img_bgr[y1:y2, x1:x2], (x1, y1, x2, y2)

    h_crop, h_rect = safe_crop(h_rect)
    v_crop, v_rect = safe_crop(v_rect)
    m_crop, m_rect = safe_crop(m_rect)

    strip_h, h_pred, h_prob, _ = extract_patch_visual_strip(h_crop, "1. BARET (Helmet)", "helmet")
    strip_v, v_pred, v_prob, _ = extract_patch_visual_strip(v_crop, "2. YELEK (Vest)", "vest")
    strip_m, m_pred, m_prob, _ = extract_patch_visual_strip(m_crop, "3. MASKE (Mask)", "mask")

    for (x1, y1, x2, y2), lbl, prd in [
        (h_rect, "1.Baret", h_pred),
        (v_rect, "2.Yelek", v_pred),
        (m_rect, "3.Maske", m_pred)
    ]:
        col = (0, 230, 0) if prd == 1 else (0, 40, 255)
        cv2.rectangle(annotated, (x1, y1), (x2, y2), col, 2)
        cv2.putText(annotated, f"{lbl}: {'VAR' if prd==1 else 'YOK'}", (x1, max(22, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, col, 2, cv2.LINE_AA)

    has_tool = len(tool_boxes) > 0
    norm_face_dist = 1.0
    norm_hand_dist = 1.0
    spark_ratio = 0.0
    tool_area_ratio = 0.0
    p_diag = float(np.sqrt((p_ref[2] - p_ref[0]) ** 2 + (p_ref[3] - p_ref[1]) ** 2))

    if has_tool:
        t_box = tool_boxes[0]
        tx1, ty1, tx2, ty2 = t_box
        cv2.rectangle(annotated, (tx1, ty1), (tx2, ty2), (0, 215, 255), 2)
        cv2.putText(annotated, "ALET (Tools)", (tx1, max(22, ty1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 215, 255), 2, cv2.LINE_AA)

        tc = (int((tx1 + tx2) / 2), int((ty1 + ty2) / 2))
        fc = (int((h_rect[0] + h_rect[2]) / 2), int((h_rect[1] + h_rect[3]) / 2))
        cv2.line(annotated, tc, fc, (255, 0, 255), 2, cv2.LINE_AA)

        norm_face_dist = min(1.0, euclidean_dist(tc, fc) / max(1.0, p_diag))
        if bare_hands:
            hc_pt = box_center(bare_hands[0])
            cv2.line(annotated, tc, (int(hc_pt[0]), int(hc_pt[1])), (0, 140, 255), 2, cv2.LINE_AA)
            norm_hand_dist = min(1.0, euclidean_dist(tc, hc_pt) / max(1.0, p_diag))

        spark_ratio = compute_spark_brightness_ratio(img_bgr, t_box)
        t_area = (tx2 - tx1) * (ty2 - ty1)
        p_area = max(1, (p_ref[2] - p_ref[0]) * (p_ref[3] - p_ref[1]))
        tool_area_ratio = min(1.0, float(t_area) / float(p_area))

    has_gloves = len(gloves_boxes) > 0
    has_eye_prot = len(eye_boxes) > 0 or (m_pred == 1)
    missing_ppe = (0 if h_pred == 1 else 1) + (0 if v_pred == 1 else 1) + (0 if has_eye_prot else 1) + (0 if has_gloves else 1)

    is_hazard = (
        (has_tool and norm_hand_dist < 0.28 and not has_gloves)
        or (has_tool and norm_face_dist < 0.35 and not has_eye_prot)
        or (has_tool and spark_ratio > 0.05 and not has_eye_prot)
        or (missing_ppe >= 2)
    )

    target_w, target_h = 840, 660
    scale = min(target_w / float(w_img), target_h / float(h_img))
    new_w, new_h = int(w_img * scale), int(h_img * scale)
    resized_scene = cv2.resize(annotated, (new_w, new_h))

    y_off = 55 + (target_h - new_h) // 2
    x_off = 20 + (target_w - new_w) // 2
    canvas[y_off:y_off + new_h, x_off:x_off + new_w] = resized_scene

    cv2.putText(canvas, f"TEML CANLI ANALIZ PANELI | Sahne: {scene_title}", (20, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.putText(canvas, "Adimlar: [1.Orijinal | 2.CLAHE | 3.HSV Maske | 4.Kontur/Hull | 5.HOG]", (885, 34),
                cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 255), 1, cv2.LINE_AA)

    rx, ry = 885, 50
    for s in (strip_h, strip_v, strip_m):
        sh, sw = s.shape[:2]
        canvas[ry:ry + sh, rx:rx + sw] = s
        ry += sh + 12

    panel_y1, panel_y2 = ry + 5, 715
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), (38, 38, 38), -1)
    border_col = (0, 0, 230) if is_hazard else (0, 200, 0)
    cv2.rectangle(canvas, (rx, panel_y1), (rx + 465, panel_y2), border_col, 2)

    cv2.putText(canvas, "ALET VE POTANSIYEL TEHLIKE ANALIZI (SH17)", (rx + 12, panel_y1 + 26),
                cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)

    metrics_lines = [
        f"El Aleti Kullanimi (Has_Tool)      : {'EVET (1.0)' if has_tool else 'HAYIR (0.0)'}",
        f"Alet - Yuz Normalize Mesafe        : {norm_face_dist:.3f}",
        f"Alet - Ciplak El Normalize Mesafe  : {norm_hand_dist:.3f}",
        f"Alet / Isci Alan Orani             : {tool_area_ratio:.3f}",
        f"HSV Parlama / Kivilcim Orani (V>240): %{spark_ratio*100:.2f}",
        f"Eksik Koruyucu Ekipman Sayisi      : {missing_ppe} / 4"
    ]

    ty = panel_y1 + 55
    for line in metrics_lines:
        cv2.putText(canvas, line, (rx + 14, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (220, 220, 220), 1, cv2.LINE_AA)
        ty += 24

    verdict_text = "KARAR: POTANSIYEL TEHLIKELI DURUM (1)" if is_hazard else "KARAR: GUVENLI CALISMA DURUMU (0)"
    cv2.rectangle(canvas, (rx + 12, panel_y2 - 48), (rx + 453, panel_y2 - 12), border_col, -1)
    cv2.putText(canvas, verdict_text, (rx + 24, panel_y2 - 24),
                cv2.FONT_HERSHEY_SIMPLEX, 0.54, (255, 255, 255), 2, cv2.LINE_AA)

    cv2.putText(
        canvas,
        "KONTROLLER -> [N]: Sonraki Sahne | [P]: Onceki Sahne | [O]: Bilgisayardan Fotograf Sec | [S]: Ekran Kaydet | [Q]: Cikis",
        (20, 742), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 180, 180), 1, cv2.LINE_AA)

    return canvas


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
    win_name = "TEML - KKD ve Potansiyel Tehlike Analiz Istasyonu"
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

        dashboard = build_dashboard_canvas(
            img_bgr,
            current.get("boxes", []),
            scene_title=f"{current['stem']} ({idx + 1}/{len(scenes)})"
        )
        cv2.imshow(win_name, dashboard)

        key = cv2.waitKey(0) & 0xFF
        if key in (ord("q"), ord("Q"), 27):
            break
        elif key in (ord("n"), ord("N"), 83):
            idx = (idx + 1) % len(scenes)
        elif key in (ord("p"), ord("P"), 81):
            idx = (idx - 1) % len(scenes)
        elif key in (ord("s"), ord("S")):
            RESULTS_DIR.mkdir(parents=True, exist_ok=True)
            save_file = RESULTS_DIR / f"demo_screenshot_{current['stem']}.png"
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

    cv2.destroyAllWindows()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TEML Canlı Jüri Sunum ve Demo Arayüzü")
    parser.add_argument("--image", type=str, default=None, help="Doğrudan tek bir harici fotoğraf ile başlatmak için yol")
    args = parser.parse_args()
    run_interactive_demo(initial_image=args.image)