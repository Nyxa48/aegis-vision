import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
import pandas as pd

from src.data_loader import compute_iou


class HaarCascadeAnalyzer:
    """
    OpenCV Haar Cascade sınıflandırıcıları ile yüz ve üst gövde tespiti yapar,
    IoU ve FPS performansını ölçer ve harici fotoğraflar için aday bölge (ROI) üretir.
    """

    def __init__(self):
        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        upperbody_xml = cv2.data.haarcascades + "haarcascade_upperbody.xml"

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.body_cascade = cv2.CascadeClassifier(upperbody_xml)

        self.hog_person = cv2.HOGDescriptor()
        self.hog_person.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect_faces(
        self, img_bgr: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5
    ) -> List[Tuple[int, int, int, int]]:
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)
        rects = self.face_cascade.detectMultiScale(
            gray,
            scaleFactor=scale_factor,
            minNeighbors=min_neighbors,
            minSize=(24, 24)
        )
        return [(int(x), int(y), int(x + w), int(y + h)) for (x, y, w, h) in rects]

    def extract_candidate_rois_from_raw_image(
        self, img_bgr: np.ndarray
    ) -> List[Dict[str, Tuple[int, int, int, int]]]:
        """
        13.1 GB veri seti olmadan dışarıdan yüklenen tek bir fotoğrafta:
        Önce Haar Cascade (Yüz/Üst Gövde) veya HOG (İnsan) ile kişiyi bulur,
        ardından geometrik oranla Baret (Üst Kafa) ve Maske (Alt Yüz) kutularını çıkarır.
        """
        h_img, w_img = img_bgr.shape[:2]
        candidates = []

        faces = self.detect_faces(img_bgr)
        for (fx1, fy1, fx2, fy2) in faces:
            fw = fx2 - fx1
            fh = fy2 - fy1
            # Yüz kutusundan yukarı doğru genişleterek Baret/Kafa aday kutusu türetme
            hx1 = max(0, int(fx1 - 0.15 * fw))
            hy1 = max(0, int(fy1 - 0.65 * fh))
            hx2 = min(w_img, int(fx2 + 0.15 * fw))
            hy2 = min(h_img, int(fy2 + 0.10 * fh))

            candidates.append({
                "face_box": (fx1, fy1, fx2, fy2),
                "head_helmet_box": (hx1, hy1, hx2, hy2)
            })

        # Eğer Haar yüz bulamazsa görüntünün merkezini varsayılan aday olarak al
        if not candidates:
            candidates.append({
                "face_box": (w_img // 4, h_img // 4, 3 * w_img // 4, 3 * h_img // 4),
                "head_helmet_box": (w_img // 4, 0, 3 * w_img // 4, h_img // 2)
            })

        return candidates

    def evaluate_haar_on_patches(
        self, patches: np.ndarray, labels: np.ndarray
    ) -> Dict[str, float]:
        """
        Test kümesindeki 64x64 yüz/maske görüntüleri üzerinde Haar Cascade'in
        tespit hızını (FPS) ve sınıflandırma metriklerini ölçer.
        """
        start_time = time.perf_counter()
        preds = []

        for patch in patches:
            # Haar Cascade yakın çekim 64x64 yamada yüz/özellik yakalayabiliyor mu?
            upscaled = cv2.resize(patch, (128, 128))
            detected = self.detect_faces(upscaled, scale_factor=1.08, min_neighbors=3)
            # Maskeli yüzde burun/ağız Haar özellikleri kapandığı için yüz bulunamama eğilimi gösterir
            preds.append(0 if len(detected) > 0 else 1)

        elapsed = max(1e-6, time.perf_counter() - start_time)
        fps = len(patches) / elapsed
        preds_arr = np.array(preds, dtype=np.int32)

        tp = int(np.sum((preds_arr == 1) & (labels == 1)))
        tn = int(np.sum((preds_arr == 0) & (labels == 0)))
        fp = int(np.sum((preds_arr == 1) & (labels == 0)))
        fn = int(np.sum((preds_arr == 0) & (labels == 1)))

        acc = (tp + tn) / float(len(labels)) if len(labels) > 0 else 0.0
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0

        return {
            "Task": "mask_vs_face_haar",
            "Algorithm": "Haar Cascade (Baseline)",
            "Test_Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "FPS": round(fps, 1),
            "TP": tp, "FP": fp, "TN": tn, "FN": fn
        }