from pathlib import Path
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from src.data_loader import SH17DataLoader, BoxAnnotation


def box_center(box: Tuple[int, int, int, int]) -> Tuple[float, float]:
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)


def euclidean_dist(pt1: Tuple[float, float], pt2: Tuple[float, float]) -> float:
    return float(np.sqrt((pt1[0] - pt2[0]) ** 2 + (pt1[1] - pt2[1]) ** 2))


def is_inside_or_near(person_box: Tuple[int, int, int, int], item_box: Tuple[int, int, int, int]) -> bool:
    """Bir ekipman veya alet kutusunun ilgili işçiye ait olup olmadığını kontrol eder."""
    ix, iy = box_center(item_box)
    px1, py1, px2, py2 = person_box
    margin_x = 0.15 * (px2 - px1)
    margin_y = 0.15 * (py2 - py1)
    return (px1 - margin_x <= ix <= px2 + margin_x) and (py1 - margin_y <= iy <= py2 + margin_y)


def compute_true_spark_ratio(img_bgr: np.ndarray, tool_box: Tuple[int, int, int, int]) -> float:
    """
    Güneşli beyaz duvarların veya parlak metal/süpürge yüzeylerinin (örn. 6857631)
    yanlışlıkla 'Kıvılcım / Ark' sanılmasını engeller.
    Gerçek kaynak/taşlama kıvılcımı için:
    1) Ortamın genelinin aşırı parlak gün ışığı olmaması,
    2) Alet kutusu içinde hem aşırı parlak çekirdek (V>245, S<35) hem de
       etrafında yüksek doygunluklu ısı/kor halesi (turuncu/sarı/mavi ark) bulunması gerekir.
    """
    h_img, w_img = img_bgr.shape[:2]
    x1, y1, x2, y2 = tool_box
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w_img, x2), min(h_img, y2)
    crop = img_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return 0.0

    # Arka plan genel parlaklık kontrolü: Güneşli açık hava / beyaz duvar ise kıvılcım değildir
    scene_gray = cv2.cvtColor(cv2.resize(img_bgr, (120, 120)), cv2.COLOR_BGR2GRAY)
    if float(np.percentile(scene_gray, 85)) > 205.0 and float(np.mean(scene_gray)) > 115.0:
        return 0.0

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    # 1. Beyaz sıcak ark çekirdeği
    core_mask = (hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 35)
    core_ratio = float(np.count_nonzero(core_mask)) / float(crop.shape[0] * crop.shape[1])

    # 2. Çevresel kor / kıvılcım halesi (Parlak turuncu/sarı veya mavi kaynak arkı)
    glow_mask = ((hsv[:, :, 0] <= 28) | (hsv[:, :, 0] >= 95)) & (hsv[:, :, 1] > 130) & (hsv[:, :, 2] > 210)
    glow_ratio = float(np.count_nonzero(glow_mask)) / float(crop.shape[0] * crop.shape[1])

    # Çekirdek çok büyükse (> %25) bu bir beyaz duvar/kağıttır, kıvılcım değildir
    if core_ratio > 0.25 or glow_ratio < 0.015:
        return 0.0

    return core_ratio if core_ratio > 0.008 else 0.0


def compute_spark_brightness_ratio(img_bgr: np.ndarray, tool_box: Tuple[int, int, int, int]) -> float:
    """HSV Value kanalında (V > 240) parlama/kıvılcım piksel oranını hesaplar."""
    return compute_true_spark_ratio(img_bgr, tool_box)


def extract_scene_hazard_features(
    img_bgr: np.ndarray, boxes: List[BoxAnnotation]
) -> List[Dict[str, float]]:
    """
    Bir görseldeki her 'person' (işçi) için alet kullanımı, uzuv mesafesi,
    HSV parlama oranı ve eksik KKD sayısına göre potansiyel tehlike kaydı üretir.
    """
    persons = [b.coords for b in boxes if b.class_name == "person"]
    records = []

    for p_box in persons:
        pw = max(1, p_box[2] - p_box[0])
        ph = max(1, p_box[3] - p_box[1])
        p_diag = float(np.sqrt(pw ** 2 + ph ** 2))
        p_center = box_center(p_box)

        # Bu işçiye ait/yakın nesneleri grupla
        local_objs: Dict[str, List[Tuple[int, int, int, int]]] = {}
        for b in boxes:
            if b.class_name == "person":
                continue
            if is_inside_or_near(p_box, b.coords):
                local_objs.setdefault(b.class_name, []).append(b.coords)

        tools = local_objs.get("tools", [])
        has_tool = 1.0 if len(tools) > 0 else 0.0

        has_gloves = len(local_objs.get("gloves", [])) > 0
        has_eye_face = (
            len(local_objs.get("glasses", [])) > 0
            or len(local_objs.get("face-guard", [])) > 0
            or len(local_objs.get("face-mask-medical", [])) > 0
        )
        has_helmet = (
            len(local_objs.get("helmet", [])) > 0
            or len(local_objs.get("ear-mufs", [])) > 0
        )
        has_vest = (
            len(local_objs.get("safety-vest", [])) > 0
            or len(local_objs.get("safety-suit", [])) > 0
            or len(local_objs.get("medical-suit", [])) > 0
        )

        missing_ppe = (
            (0 if has_gloves else 1)
            + (0 if has_eye_face else 1)
            + (0 if has_helmet else 1)
            + (0 if has_vest else 1)
        )

        if not tools:
            records.append({
                "Has_Tool": 0.0,
                "Norm_Tool_Face_Dist": 1.0,
                "Norm_Tool_BareHand_Dist": 1.0,
                "Tool_Area_Ratio": 0.0,
                "Spark_Brightness_Ratio": 0.0,
                "Missing_PPE_Count": float(missing_ppe),
                "Potential_Hazard_Label": 1 if missing_ppe >= 3 else 0
            })
            continue

        closest_tool = min(tools, key=lambda tb: euclidean_dist(p_center, box_center(tb)))
        t_center = box_center(closest_tool)
        t_area = float((closest_tool[2] - closest_tool[0]) * (closest_tool[3] - closest_tool[1]))
        tool_area_ratio = min(1.0, t_area / float(pw * ph))

        faces_heads = local_objs.get("face", []) + local_objs.get("head", [])
        if faces_heads:
            d_face = min(euclidean_dist(t_center, box_center(fh)) for fh in faces_heads)
            norm_face_dist = min(1.0, d_face / p_diag)
        else:
            norm_face_dist = 0.5

        bare_hands = local_objs.get("hands", [])
        if bare_hands:
            d_hand = min(euclidean_dist(t_center, box_center(bh)) for bh in bare_hands)
            norm_hand_dist = min(1.0, d_hand / p_diag)
        else:
            norm_hand_dist = 1.0

        spark_ratio = compute_spark_brightness_ratio(img_bgr, closest_tool)

        # Potansiyel Tehlike Karar Kriteri
        hazard_label = int(
            (norm_hand_dist < 0.26 and not has_gloves)
            or (norm_face_dist < 0.34 and not has_eye_face)
            or (spark_ratio > 0.015 and not has_eye_face)
            or (missing_ppe >= 2)
        )

        records.append({
            "Has_Tool": has_tool,
            "Norm_Tool_Face_Dist": round(norm_face_dist, 4),
            "Norm_Tool_BareHand_Dist": round(norm_hand_dist, 4),
            "Tool_Area_Ratio": round(tool_area_ratio, 4),
            "Spark_Brightness_Ratio": round(spark_ratio, 4),
            "Missing_PPE_Count": float(missing_ppe),
            "Potential_Hazard_Label": hazard_label
        })

    return records


def build_sh17_hazard_dataset(loader: SH17DataLoader, split_file: str = "train_files.txt", max_images: int = 800) -> pd.DataFrame:
    """SH17 görsellerini tarayarak Potansiyel Tehlike Analizi tablosunu üretir."""
    stems = loader.load_split_stems(split_file)[:max_images]
    all_rows = []

    for stem in stems:
        img_path = loader._find_image_path(stem)
        if img_path is None:
            continue
        try:
            img = cv2.imread(str(img_path))
        except Exception:
            continue
        if img is None:
            continue
        h, w = img.shape[:2]
        boxes = loader._parse_annotations(stem, w, h)
        rows = extract_scene_hazard_features(img, boxes)
        all_rows.extend(rows)

    return pd.DataFrame(all_rows)