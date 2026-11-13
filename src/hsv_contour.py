from typing import Optional, Tuple
import cv2
import numpy as np
import pandas as pd

from configs.params import PPE_HSV_RANGES


FEATURE_NAMES = [
    "Area",
    "Perimeter",
    "AspectRatio",
    "Extent",
    "Solidity",
    "Circularity",
    "PPE_Color_Ratio",
    "Mean_Saturation",
    "Mean_Value"
]

_MORPH_KERNEL_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))


def create_hsv_range_mask(hsv_img: np.ndarray, keys: Optional[Tuple[str, ...]] = None) -> np.ndarray:
    """Seçilen KKD HSV renk aralıklarını birleştirip ham ikili maske üretir."""
    selected = PPE_HSV_RANGES.keys() if keys is None else keys
    combined_mask = np.zeros(hsv_img.shape[:2], dtype=np.uint8)
    for key in selected:
        lower, upper = PPE_HSV_RANGES[key]
        combined_mask = cv2.bitwise_or(combined_mask, cv2.inRange(hsv_img, lower, upper))
    return combined_mask


def create_combined_ppe_mask(hsv_img: np.ndarray) -> np.ndarray:
    """Baret, yelek ve maske için tanımlı HSV aralıklarını birleştirip ikili maske üretir."""
    combined_mask = create_hsv_range_mask(hsv_img)
    # Morfolojik Gürültü Temizliği (Açma + Kapama)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_OPEN, _MORPH_KERNEL_3X3)
    combined_mask = cv2.morphologyEx(combined_mask, cv2.MORPH_CLOSE, _MORPH_KERNEL_3X3)
    return combined_mask


def extract_hsv_patch_artifacts(
    patch_bgr: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, Optional[np.ndarray], np.ndarray]:
    """
    64x64 kırpılmış görüntüden tek geçişte HSV haritası, KKD renk maskesi,
    en büyük kontur ve 9 boyutlu öznitelik vektörünü üretir.
    """
    blurred = cv2.GaussianBlur(patch_bgr, (3, 3), 0)
    hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
    mask = create_combined_ppe_mask(hsv)

    total_pixels = float(mask.shape[0] * mask.shape[1])
    color_ratio = float(np.sum(mask > 0)) / total_pixels if total_pixels > 0 else 0.0
    mean_sat = float(np.mean(hsv[:, :, 1])) / 255.0
    mean_val = float(np.mean(hsv[:, :, 2])) / 255.0

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        feats = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, color_ratio, mean_sat, mean_val], dtype=np.float32)
        return hsv, mask, None, feats

    cnt = max(contours, key=cv2.contourArea)
    area = float(cv2.contourArea(cnt))
    if area < 12.0:
        feats = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, color_ratio, mean_sat, mean_val], dtype=np.float32)
        return hsv, mask, cnt, feats

    perimeter = float(cv2.arcLength(cnt, True))
    _, _, w, h = cv2.boundingRect(cnt)
    aspect_ratio = float(w) / float(h) if h > 0 else 0.0
    rect_area = float(w * h)
    extent = area / rect_area if rect_area > 0 else 0.0

    hull = cv2.convexHull(cnt)
    hull_area = float(cv2.contourArea(hull))
    solidity = area / hull_area if hull_area > 0 else 0.0

    circularity = (4.0 * np.pi * area) / (perimeter ** 2) if perimeter > 0 else 0.0

    feats = np.array(
        [area, perimeter, aspect_ratio, extent, solidity, circularity, color_ratio, mean_sat, mean_val],
        dtype=np.float32
    )
    return hsv, mask, cnt, feats


def extract_hsv_contour_features(patch_bgr: np.ndarray) -> np.ndarray:
    """
    64x64 kırpılmış görüntüden HSV renk oranlarını ve en büyük konturun
    geometrik özelliklerini (9 boyutlu sayısal vektör) çıkarır.
    """
    return extract_hsv_patch_artifacts(patch_bgr)[3]


def build_hsv_contour_dataframe(patches: np.ndarray, labels: np.ndarray) -> pd.DataFrame:
    """
    Selma Hoca'nın istediği Ortalama, Standart Sapma ve Korelasyon Matrisi için
    tüm kırpılmış görüntülerden tablosal veri seti (DataFrame) üretir.
    """
    rows = [extract_hsv_contour_features(p) for p in patches]
    df = pd.DataFrame(rows, columns=FEATURE_NAMES)
    df["Target"] = labels
    return df


def render_hog_orientation_canvas(gray_img: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """
    64x64 gri görüntü üzerinde 8x8 hücrelerin baskın gradyan yönelimlerini
    gerçek vektör çizgileri olarak çizer (HOG'un ne gördüğünü somutlaştırır).
    """
    if gray_img.ndim == 3:
        gray_img = cv2.cvtColor(gray_img, cv2.COLOR_BGR2GRAY)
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
