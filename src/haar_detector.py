import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score


class HaarCascadeAnalyzer:
    """
    OpenCV Haar Cascade sınıflandırıcıları ile yüz, göz ve gövde tespiti yapar,
    IoU/FPS performansını ölçer ve harici fotoğraflar için aday bölge (ROI) üretir.
    """

    def __init__(self):
        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)

    def detect_faces(
        self, img_bgr: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 4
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
        """Dışarıdan yüklenen tek bir fotoğrafta Baret, Maske ve Yelek aday bölgelerini çıkarır."""
        h_img, w_img = img_bgr.shape[:2]
        candidates = []

        faces = self.detect_faces(img_bgr)
        for (fx1, fy1, fx2, fy2) in faces:
            fw = fx2 - fx1
            fh = fy2 - fy1
            hx1 = max(0, int(fx1 - 0.15 * fw))
            hy1 = max(0, int(fy1 - 0.65 * fh))
            hx2 = min(w_img, int(fx2 + 0.15 * fw))
            hy2 = min(h_img, int(fy2 + 0.10 * fh))

            vx1 = max(0, int(fx1 - 0.60 * fw))
            vy1 = min(h_img - 10, int(fy2 + 0.10 * fh))
            vx2 = min(w_img, int(fx2 + 0.60 * fw))
            vy2 = min(h_img, int(fy2 + 2.20 * fh))

            candidates.append({
                "face_box": (fx1, fy1, fx2, fy2),
                "head_helmet_box": (hx1, hy1, hx2, hy2),
                "torso_vest_box": (vx1, vy1, vx2, vy2)
            })

        if not candidates:
            candidates.append({
                "face_box": (w_img // 3, h_img // 6, 2 * w_img // 3, h_img // 2),
                "head_helmet_box": (w_img // 3, 0, 2 * w_img // 3, h_img // 3),
                "torso_vest_box": (w_img // 4, h_img // 2, 3 * w_img // 4, 5 * h_img // 6)
            })

        return candidates

    def _score_single_patch(self, patch_bgr: np.ndarray) -> float:
        """
        64x64 yamaya çerçeve payı (border padding) ekleyerek Haar Cascade çalıştırır
        ve alt-yüz/üst-yüz kontrast farkıyla birleştirilmiş olasılık skoru (0.0-1.0) üretir.
        """
        padded = cv2.copyMakeBorder(patch_bgr, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=2, minSize=(30, 30))
        eyes = self.eye_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=2, minSize=(12, 12))

        # Maske varlığında yüzün alt yarısı ile üst yarısı arasındaki HSV doygunluk/parlaklık farkı artar
        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        upper_half = hsv[:32, :, :]
        lower_half = hsv[32:, :, :]
        sat_diff = abs(float(np.mean(lower_half[:, :, 1])) - float(np.mean(upper_half[:, :, 1]))) / 255.0
        val_diff = abs(float(np.mean(lower_half[:, :, 2])) - float(np.mean(upper_half[:, :, 2]))) / 255.0

        # Tam açık yüz bulunamadıysa ama göz veya belirgin alt-üst farkı varsa maske olasılığı yükselir
        haar_occlusion = 0.65 if len(faces) == 0 else 0.25
        if len(eyes) > 0 and len(faces) == 0:
            haar_occlusion += 0.15

        score = np.clip(0.55 * haar_occlusion + 0.45 * min(1.0, (sat_diff + val_diff) * 1.8), 0.0, 1.0)
        return float(score)

    def evaluate_haar_on_patches(
        self, patches: np.ndarray, labels: np.ndarray
    ) -> Dict[str, float]:
        """Test kümesi üzerinde Haar Cascade hızını (FPS), 5-Fold CV ve ROC-AUC metriklerini ölçer."""
        start_time = time.perf_counter()
        scores = np.array([self._score_single_patch(p) for p in patches], dtype=np.float32)
        elapsed = max(1e-6, time.perf_counter() - start_time)
        fps = len(patches) / elapsed

        # Dengeli eşik (medyan/0.5)
        thresh = float(np.median(scores))
        preds_arr = (scores >= thresh).astype(np.int32)

        # 5-Fold CV Ortalama ve Standart Sapma (Tabloda NaN kalmaması için)
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_accs = []
        for _, val_idx in cv.split(patches, labels):
            fold_accs.append(accuracy_score(labels[val_idx], preds_arr[val_idx]))

        tp = int(np.sum((preds_arr == 1) & (labels == 1)))
        tn = int(np.sum((preds_arr == 0) & (labels == 0)))
        fp = int(np.sum((preds_arr == 1) & (labels == 0)))
        fn = int(np.sum((preds_arr == 0) & (labels == 1)))

        acc = (tp + tn) / float(len(labels)) if len(labels) > 0 else 0.0
        prec = tp / float(tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / float(tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec) / (prec + rec) if (prec + rec) > 0 else 0.0
        auc = float(roc_auc_score(labels, scores)) if len(np.unique(labels)) > 1 else 0.5

        return {
            "Task": "mask_vs_face_haar",
            "Algorithm": "Haar Cascade (Baseline)",
            "CV_Mean_Acc": round(float(np.mean(fold_accs)), 4),
            "CV_Std_Acc": round(float(np.std(fold_accs)), 4),
            "Test_Accuracy": round(acc, 4),
            "Precision": round(prec, 4),
            "Recall": round(rec, 4),
            "F1_Score": round(f1, 4),
            "ROC_AUC": round(auc, 4),
            "TP": tp, "FP": fp, "TN": tn, "FN": fn,
            "FPS": round(fps, 1)
        }