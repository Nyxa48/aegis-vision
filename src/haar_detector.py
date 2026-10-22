import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import accuracy_score, roc_auc_score

from configs.params import PPE_HSV_RANGES
from src.data_loader import compute_iou


class HaarCascadeAnalyzer:
    def __init__(self):
        face_xml = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        profile_xml = cv2.data.haarcascades + "haarcascade_profileface.xml"
        eye_xml = cv2.data.haarcascades + "haarcascade_eye.xml"
        upper_xml = cv2.data.haarcascades + "haarcascade_upperbody.xml"

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.profile_cascade = cv2.CascadeClassifier(profile_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)
        self.upper_cascade = cv2.CascadeClassifier(upper_xml)

        self.hog_people = cv2.HOGDescriptor()
        self.hog_people.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def _is_plausible_face_patch(self, patch_bgr: np.ndarray) -> bool:
        """
        Taşlama taşı, tekerlek veya demir kiriş gibi dokuların Haar Cascade tarafından
        yüz sanılmasını önlemek için YCrCb/HSV ten ve yüz kontrast dağılımını kontrol eder.
        """
        if patch_bgr is None or patch_bgr.size == 0:
            return False
        resized = cv2.resize(patch_bgr, (48, 48))
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

        # YCrCb ten rengi veya maskeli yüz (mavi/beyaz/sarı) oranı
        skin_mask = cv2.inRange(ycrcb, np.array([35, 132, 75]), np.array([250, 178, 130]))
        ppe_mask = cv2.inRange(hsv, np.array([0, 0, 185]), np.array([179, 45, 255])) | \
                   cv2.inRange(hsv, np.array([90, 60, 70]), np.array([135, 255, 255]))

        skin_ratio = float(np.count_nonzero(skin_mask)) / float(48 * 48)
        ppe_ratio = float(np.count_nonzero(ppe_mask)) / float(48 * 48)
        gray_std = float(np.std(ycrcb[:, :, 0]))

        return (skin_ratio > 0.14 or (skin_ratio > 0.06 and ppe_ratio > 0.18)) and (gray_std > 18.0)

    def detect_faces(
        self, img_bgr: np.ndarray, scale_factor: float = 1.1, min_neighbors: int = 5
    ) -> List[Tuple[int, int, int, int]]:
        h_img, w_img = img_bgr.shape[:2]
        min_dim = max(36, int(min(h_img, w_img) * 0.07))
        max_dim = int(min(h_img, w_img) * 0.45)

        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        raw_rects = []
        for cascade in (self.face_cascade, self.profile_cascade):
            found = cascade.detectMultiScale(
                gray, scaleFactor=scale_factor, minNeighbors=min_neighbors,
                minSize=(min_dim, min_dim), maxSize=(max_dim, max_dim)
            )
            for (x, y, w, h) in found:
                raw_rects.append((int(x), int(y), int(x + w), int(y + h)))

        flipped = cv2.flip(gray, 1)
        f_rects = self.profile_cascade.detectMultiScale(
            flipped, scaleFactor=scale_factor, minNeighbors=min_neighbors,
            minSize=(min_dim, min_dim), maxSize=(max_dim, max_dim)
        )
        for (x, y, w, h) in f_rects:
            raw_rects.append((int(w_img - x - w), int(y), int(w_img - x), int(y + h)))

        # Yanlış pozitifleri (taşlama taşı, metal ızgara vb.) filtrele ve alt %20 zemini ele
        valid_faces = []
        for (x1, y1, x2, y2) in raw_rects:
            if y1 > int(h_img * 0.72):
                continue
            patch = img_bgr[max(0, y1):min(h_img, y2), max(0, x1):min(w_img, x2)]
            if self._is_plausible_face_patch(patch):
                valid_faces.append((x1, y1, x2, y2))

        valid_faces.sort(key=lambda r: (r[2] - r[0]) * (r[3] - r[1]), reverse=True)
        deduped = []
        for r in valid_faces:
            if not any(compute_iou(r, ex) > 0.35 for ex in deduped):
                deduped.append(r)
        return deduped

    def detect_all_workers_in_wild_image(self, img_bgr: np.ndarray) -> List[Dict]:
        """
        İnternetten rastgele indirilen etiketsiz fotoğraflarda:
        1) HSV Fosforlu Yelek ve Baret Renk Kümeleri (Kontur Analizi)
        2) Doğrulanmış Haar Yüz / Profil Tespiti
        3) HOG Tam Boy İnsan Tespiti
        yöntemlerini birleştirerek sahnedeki TÜM işçileri ve alt bölgelerini çıkarır.
        """
        h_img, w_img = img_bgr.shape[:2]
        img_area = float(h_img * w_img)
        synthetic_boxes: List[Dict] = []
        worker_persons: List[Tuple[int, int, int, int]] = []

        # ADIM 1: HSV Yelek (Turuncu / Sarı-Yeşil) Konturlarından İşçi Tespiti
        blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        vest_mask = cv2.inRange(hsv, PPE_HSV_RANGES["orange"][0], PPE_HSV_RANGES["orange"][1]) | \
                    cv2.inRange(hsv, PPE_HSV_RANGES["yellow_green"][0], PPE_HSV_RANGES["yellow_green"][1])

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        vest_mask = cv2.morphologyEx(vest_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        vest_mask = cv2.morphologyEx(vest_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(vest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:6]:
            area = float(cv2.contourArea(cnt))
            if area < img_area * 0.012 or area > img_area * 0.45:
                continue
            vx, vy, vw, vh = cv2.boundingRect(cnt)
            ar = float(vw) / float(max(1, vh))
            # Yelek/gövde oranı ve kafa için üstte yer bulunması şartı
            if 0.35 <= ar <= 1.65 and vy > int(h_img * 0.08):
                vest_box = (vx, vy, vx + vw, vy + vh)
                # Yeleğin üstünde kafa/baret ve yüz bölgesini anatomik oranla konumlandır
                head_h = int(vh * 0.62)
                head_w = int(vw * 0.72)
                hx1 = max(0, int(vx + (vw - head_w) * 0.5))
                hy1 = max(0, int(vy - head_h * 0.95))
                hx2 = min(w_img, hx1 + head_w)
                hy2 = min(h_img, int(vy + head_h * 0.12))

                fx1 = max(0, int(hx1 + head_w * 0.08))
                fy1 = max(0, int(hy1 + (hy2 - hy1) * 0.38))
                fx2 = min(w_img, int(hx2 - head_w * 0.08))
                fy2 = min(h_img, int(hy2 + (hy2 - hy1) * 0.15))

                px1 = max(0, int(vx - 0.22 * vw))
                py1 = hy1
                px2 = min(w_img, int(vx + 1.22 * vw))
                py2 = min(h_img, int(vy + 1.85 * vh))
                p_box = (px1, py1, px2, py2)

                if not any(compute_iou(p_box, ep) > 0.40 for ep in worker_persons):
                    worker_persons.append(p_box)
                    synthetic_boxes.append({"class_name": "person", "coords": list(p_box)})
                    synthetic_boxes.append({"class_name": "safety-vest", "coords": list(vest_box)})
                    synthetic_boxes.append({"class_name": "head", "coords": [hx1, hy1, hx2, hy2]})
                    synthetic_boxes.append({"class_name": "face", "coords": [fx1, fy1, fx2, fy2]})

        # ADIM 2: Doğrulanmış Haar Yüzlerinden İşçi Tespiti (Yeleksiz işçiler için)
        faces = self.detect_faces(img_bgr)
        for (fx1, fy1, fx2, fy2) in faces[:4]:
            fw, fh = fx2 - fx1, fy2 - fy1
            hx1 = max(0, int(fx1 - 0.22 * fw))
            hy1 = max(0, int(fy1 - 0.60 * fh))
            hx2 = min(w_img, int(fx2 + 0.22 * fw))
            hy2 = min(h_img, int(fy2 + 0.05 * fh))

            vx1 = max(0, int(fx1 - 0.90 * fw))
            vy1 = min(h_img - 20, int(fy2 + 0.10 * fh))
            vx2 = min(w_img, int(fx2 + 0.90 * fw))
            vy2 = min(h_img, int(fy2 + 2.70 * fh))

            p_box = (min(hx1, vx1), hy1, max(hx2, vx2), vy2)
            if not any(compute_iou(p_box, ep) > 0.35 for ep in worker_persons):
                worker_persons.append(p_box)
                synthetic_boxes.append({"class_name": "person", "coords": list(p_box)})
                synthetic_boxes.append({"class_name": "head", "coords": [hx1, hy1, hx2, hy2]})
                synthetic_boxes.append({"class_name": "face", "coords": [fx1, fy1, fx2, fy2]})

        # ADIM 3: Hiçbiri bulunamadıysa HOG İnsan Dedektörü ile tam boy çalışan ara
        if not worker_persons:
            scale_hog = min(1.0, 800.0 / float(max(h_img, w_img)))
            small_bgr = cv2.resize(img_bgr, (int(w_img * scale_hog), int(h_img * scale_hog)))
            rects, _ = self.hog_people.detectMultiScale(small_bgr, winStride=(8, 8), padding=(16, 16), scale=1.05)
            for (x, y, w, h) in rects[:3]:
                px1, py1 = int(x / scale_hog), int(y / scale_hog)
                px2, py2 = int((x + w) / scale_hog), int((y + h) / scale_hog)
                pw, ph = px2 - px1, py2 - py1
                p_box = (px1, py1, px2, py2)
                if not any(compute_iou(p_box, ep) > 0.40 for ep in worker_persons):
                    worker_persons.append(p_box)
                    hx1, hy1 = int(px1 + 0.25 * pw), py1
                    hx2, hy2 = int(px2 - 0.25 * pw), int(py1 + 0.22 * ph)
                    synthetic_boxes.append({"class_name": "person", "coords": list(p_box)})
                    synthetic_boxes.append({"class_name": "head", "coords": [hx1, hy1, hx2, hy2]})

        return synthetic_boxes

    def extract_candidate_rois_from_raw_image(
        self, img_bgr: np.ndarray
    ) -> List[Dict[str, Tuple[int, int, int, int]]]:
        h_img, w_img = img_bgr.shape[:2]
        boxes = self.detect_all_workers_in_wild_image(img_bgr)
        persons = [tuple(b["coords"]) for b in boxes if b["class_name"] == "person"]
        if persons:
            px1, py1, px2, py2 = persons[0]
            pw, ph = max(1, px2 - px1), max(1, py2 - py1)
            return [{
                "head_helmet_box": (int(px1 + 0.22 * pw), py1, int(px2 - 0.22 * pw), int(py1 + 0.24 * ph)),
                "face_box": (int(px1 + 0.26 * pw), int(py1 + 0.10 * ph), int(px2 - 0.26 * pw), int(py1 + 0.28 * ph)),
                "torso_vest_box": (int(px1 + 0.15 * pw), int(py1 + 0.26 * ph), int(px2 - 0.15 * pw), int(py1 + 0.72 * ph))
            }]

        cx1, cx2 = int(w_img * 0.28), int(w_img * 0.72)
        return [{
            "head_helmet_box": (cx1, int(h_img * 0.12), cx2, int(h_img * 0.30)),
            "face_box": (cx1, int(h_img * 0.22), cx2, int(h_img * 0.38)),
            "torso_vest_box": (int(w_img * 0.22), int(h_img * 0.36), int(w_img * 0.78), int(h_img * 0.70))
        }]

    def _score_single_patch(self, patch_bgr: np.ndarray) -> float:
        padded = cv2.copyMakeBorder(patch_bgr, 24, 24, 24, 24, cv2.BORDER_REPLICATE)
        gray = cv2.cvtColor(padded, cv2.COLOR_BGR2GRAY)
        gray = cv2.equalizeHist(gray)

        faces = self.face_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=2, minSize=(30, 30))
        eyes = self.eye_cascade.detectMultiScale(gray, scaleFactor=1.08, minNeighbors=2, minSize=(12, 12))

        hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)
        upper_half = hsv[:32, :, :]
        lower_half = hsv[32:, :, :]
        sat_diff = abs(float(np.mean(lower_half[:, :, 1])) - float(np.mean(upper_half[:, :, 1]))) / 255.0
        val_diff = abs(float(np.mean(lower_half[:, :, 2])) - float(np.mean(upper_half[:, :, 2]))) / 255.0

        haar_occlusion = 0.65 if len(faces) == 0 else 0.25
        if len(eyes) > 0 and len(faces) == 0:
            haar_occlusion += 0.15

        score = np.clip(0.55 * haar_occlusion + 0.45 * min(1.0, (sat_diff + val_diff) * 1.8), 0.0, 1.0)
        return float(score)

    def evaluate_haar_on_patches(
        self, patches: np.ndarray, labels: np.ndarray
    ) -> Dict[str, float]:
        start_time = time.perf_counter()
        scores = np.array([self._score_single_patch(p) for p in patches], dtype=np.float32)
        elapsed = max(1e-6, time.perf_counter() - start_time)
        fps = len(patches) / elapsed

        thresh = float(np.median(scores))
        preds_arr = (scores >= thresh).astype(np.int32)

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        fold_accs = [accuracy_score(labels[val_idx], preds_arr[val_idx]) for _, val_idx in cv.split(patches, labels)]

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