import time
from typing import Dict, List, Tuple, Optional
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

        self.face_cascade = cv2.CascadeClassifier(face_xml)
        self.profile_cascade = cv2.CascadeClassifier(profile_xml)
        self.eye_cascade = cv2.CascadeClassifier(eye_xml)

        self.hog_people = cv2.HOGDescriptor()
        self.hog_people.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def _is_plausible_face_patch(self, patch_bgr: np.ndarray) -> bool:
        if patch_bgr is None or patch_bgr.size == 0:
            return False
        resized = cv2.resize(patch_bgr, (48, 48))
        ycrcb = cv2.cvtColor(resized, cv2.COLOR_BGR2YCrCb)
        hsv = cv2.cvtColor(resized, cv2.COLOR_BGR2HSV)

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

    def _find_helmet_near_torso(
        self, hsv_img: np.ndarray, vest_box: Tuple[int, int, int, int]
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Çalışan öne/yana eğilmiş olsa bile yeleğin üst, sol-üst ve sağ-üst komşuluğunda
        baret kubbe konturu (Sarı, Beyaz, Mavi, Kırmızı, Turuncu) arar.
        """
        h_img, w_img = hsv_img.shape[:2]
        vx1, vy1, vx2, vy2 = vest_box
        vw, vh = max(1, vx2 - vx1), max(1, vy2 - vy1)

        sx1 = max(0, int(vx1 - 0.55 * vw))
        sy1 = max(0, int(vy1 - 0.85 * vh))
        sx2 = min(w_img, int(vx2 + 0.55 * vw))
        sy2 = min(h_img, int(vy1 + 0.38 * vh))
        if sx2 <= sx1 + 15 or sy2 <= sy1 + 15:
            return None

        roi_hsv = hsv_img[sy1:sy2, sx1:sx2]
        # Baret renk maskesi (Sarı/Yeşil, Beyaz, Mavi, Kırmızı)
        h_mask = (
            cv2.inRange(roi_hsv, PPE_HSV_RANGES["yellow_green"][0], PPE_HSV_RANGES["yellow_green"][1])
            | cv2.inRange(roi_hsv, PPE_HSV_RANGES["blue"][0], PPE_HSV_RANGES["blue"][1])
            | cv2.inRange(roi_hsv, PPE_HSV_RANGES["red_low"][0], PPE_HSV_RANGES["red_low"][1])
            | cv2.inRange(roi_hsv, PPE_HSV_RANGES["red_high"][0], PPE_HSV_RANGES["red_high"][1])
            | cv2.inRange(roi_hsv, PPE_HSV_RANGES["white"][0], PPE_HSV_RANGES["white"][1])
        )

        # Yeleğin kendisiyle çakışan alt kısmı maskeden çıkar
        vest_local_y1 = max(0, vy1 - sy1)
        vest_local_x1 = max(0, vx1 - sx1)
        vest_local_x2 = min(sx2 - sx1, vx2 - sx1)
        h_mask[vest_local_y1:, vest_local_x1:vest_local_x2] = 0

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        h_mask = cv2.morphologyEx(h_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        h_mask = cv2.morphologyEx(h_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(h_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        best_box = None
        best_score = 0.0
        min_area = (vw * vh) * 0.05
        max_area = (vw * vh) * 0.65

        for cnt in contours:
            area = float(cv2.contourArea(cnt))
            if area < min_area or area > max_area:
                continue
            bx, by, bw, bh = cv2.boundingRect(cnt)
            ar = float(bw) / float(max(1, bh))
            if not (0.55 <= ar <= 1.85):
                continue
            hull = cv2.convexHull(cnt)
            hull_area = float(cv2.contourArea(hull))
            solidity = area / hull_area if hull_area > 0 else 0.0
            if solidity < 0.62:
                continue

            score = area * solidity
            if score > best_score:
                best_score = score
                best_box = (sx1 + bx, sy1 + by, sx1 + bx + bw, sy1 + by + bh)

        return best_box

    def _find_sparks_or_tool_near_worker(
        self, hsv_img: np.ndarray, p_box: Tuple[int, int, int, int]
    ) -> Optional[Tuple[int, int, int, int]]:
        """
        Harici fotoğraflarda çalışanın çevresinde taşlama/kaynak kıvılcımı (parlak çekirdek + kor halesi)
        varsa alet/ekipman (tools) kutusunu otomatik tespit eder.
        """
        h_img, w_img = hsv_img.shape[:2]
        px1, py1, px2, py2 = p_box
        pw, ph = max(1, px2 - px1), max(1, py2 - py1)

        tx1 = max(0, int(px1 - 0.45 * pw))
        ty1 = max(0, int(py1 + 0.10 * ph))
        tx2 = min(w_img, int(px2 + 0.35 * pw))
        ty2 = min(h_img, int(py2))
        if tx2 <= tx1 + 20 or ty2 <= ty1 + 20:
            return None

        roi = hsv_img[ty1:ty2, tx1:tx2]
        # 1. Aşırı parlak beyaz/sarı kıvılcım çekirdeği
        core = cv2.inRange(roi, np.array([0, 0, 242]), np.array([179, 55, 255]))
        # 2. Çevresindeki parlak turuncu/altın ateş/kıvılcım halesi
        glow = cv2.inRange(roi, np.array([6, 130, 200]), np.array([28, 255, 255]))

        # Çekirdeği genişletip kor halesi ile kesiştir (Böylece düz beyaz duvarlar elenir, sadece gerçek ateş/kıvılcım kalır)
        k_dilate = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (15, 15))
        spark_zone = cv2.dilate(core, k_dilate) & cv2.dilate(glow, k_dilate)

        spark_pixels = int(np.count_nonzero(spark_zone))
        if spark_pixels < int((tx2 - tx1) * (ty2 - ty1) * 0.012):
            return None

        contours, _ = cv2.findContours(spark_zone, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return None

        cnt = max(contours, key=cv2.contourArea)
        bx, by, bw, bh = cv2.boundingRect(cnt)
        # Kıvılcım kaynağını ve aleti kapsayacak kutu
        return (
            max(0, tx1 + bx - int(0.15 * bw)),
            max(0, ty1 + by - int(0.15 * bh)),
            min(w_img, tx1 + bx + bw + int(0.15 * bw)),
            min(h_img, ty1 + by + bh + int(0.15 * bh))
        )

    def detect_all_workers_in_wild_image(self, img_bgr: np.ndarray) -> List[Dict]:
        """
        İnternetten rastgele indirilen etiketsiz fotoğraflarda tüm işçileri,
        eğik duran baretlerini ve aktif taşlama/kaynak aletlerini tespit eder.
        """
        h_img, w_img = img_bgr.shape[:2]
        img_area = float(h_img * w_img)
        synthetic_boxes: List[Dict] = []
        worker_persons: List[Tuple[int, int, int, int]] = []

        blurred = cv2.GaussianBlur(img_bgr, (5, 5), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)

        # ADIM 1: HSV Yelek (Turuncu / Sarı-Yeşil) Konturlarından İşçi Tespiti
        vest_mask = cv2.inRange(hsv, PPE_HSV_RANGES["orange"][0], PPE_HSV_RANGES["orange"][1]) | \
                    cv2.inRange(hsv, PPE_HSV_RANGES["yellow_green"][0], PPE_HSV_RANGES["yellow_green"][1])

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (7, 7))
        vest_mask = cv2.morphologyEx(vest_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
        vest_mask = cv2.morphologyEx(vest_mask, cv2.MORPH_OPEN, kernel, iterations=1)

        contours, _ = cv2.findContours(vest_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        contours = sorted(contours, key=cv2.contourArea, reverse=True)

        for cnt in contours[:6]:
            area = float(cv2.contourArea(cnt))
            if area < img_area * 0.012 or area > img_area * 0.48:
                continue
            vx, vy, vw, vh = cv2.boundingRect(cnt)
            ar = float(vw) / float(max(1, vh))
            if 0.35 <= ar <= 1.65 and vy > int(h_img * 0.06):
                vest_box = (vx, vy, vx + vw, vy + vh)

                # Önce yeleğin çevresinde (sol-üst, üst, sağ-üst) gerçek bir baret kubbesi var mı ara!
                detected_helmet = self._find_helmet_near_torso(hsv, vest_box)
                if detected_helmet is not None:
                    hx1, hy1, hx2, hy2 = detected_helmet
                    hw, hh = max(1, hx2 - hx1), max(1, hy2 - hy1)
                    head_cls = "helmet"
                    # Yüz kutusunu baretin hemen alt-orta hizasına yerleştir
                    fx1 = max(0, int(hx1 + 0.08 * hw))
                    fy1 = max(0, int(hy2 - 0.15 * hh))
                    fx2 = min(w_img, int(hx2 - 0.08 * hw))
                    fy2 = min(h_img, int(hy2 + 0.75 * hh))
                else:
                    head_h = int(vh * 0.58)
                    head_w = int(vw * 0.68)
                    hx1 = max(0, int(vx + (vw - head_w) * 0.5))
                    hy1 = max(0, int(vy - head_h * 0.92))
                    hx2 = min(w_img, hx1 + head_w)
                    hy2 = min(h_img, int(vy + head_h * 0.12))
                    head_cls = "head"

                    fx1 = max(0, int(hx1 + head_w * 0.08))
                    fy1 = max(0, int(hy1 + (hy2 - hy1) * 0.38))
                    fx2 = min(w_img, int(hx2 - head_w * 0.08))
                    fy2 = min(h_img, int(hy2 + (hy2 - hy1) * 0.15))

                px1 = max(0, min(hx1, int(vx - 0.25 * vw)))
                py1 = max(0, min(hy1, vy))
                px2 = min(w_img, max(hx2, int(vx + 1.25 * vw)))
                py2 = min(h_img, int(vy + 1.80 * vh))
                p_box = (px1, py1, px2, py2)

                if not any(compute_iou(p_box, ep) > 0.40 for ep in worker_persons):
                    worker_persons.append(p_box)
                    synthetic_boxes.append({"class_name": "person", "coords": list(p_box)})
                    synthetic_boxes.append({"class_name": "safety-vest", "coords": list(vest_box)})
                    synthetic_boxes.append({"class_name": head_cls, "coords": [hx1, hy1, hx2, hy2]})
                    synthetic_boxes.append({"class_name": "face", "coords": [fx1, fy1, fx2, fy2]})

                    # Çalışanın önünde aktif kıvılcım/taşlama aleti var mı kontrol et
                    tool_box = self._find_sparks_or_tool_near_worker(hsv, p_box)
                    if tool_box is not None:
                        synthetic_boxes.append({"class_name": "tools", "coords": list(tool_box)})

        # ADIM 2: Doğrulanmış Haar Yüzlerinden İşçi Tespiti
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

        # ADIM 3: HOG Tam Boy İnsan Tespiti Yedeği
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
        self, patches: np.ndarray, labels: np.ndarray, calibrated_thresh: float = 0.48
    ) -> Dict[str, float]:
        start_time = time.perf_counter()
        scores = np.array([self._score_single_patch(p) for p in patches], dtype=np.float32)
        elapsed = max(1e-6, time.perf_counter() - start_time)
        fps = len(patches) / elapsed

        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        candidate_thresholds = np.linspace(0.20, 0.80, 61)
        fold_accs = []

        for train_idx, val_idx in cv.split(patches, labels):
            train_s = scores[train_idx]
            train_y = labels[train_idx]

            best_f1 = -1.0
            best_t = 0.50
            for t in candidate_thresholds:
                pred_t = (train_s >= t).astype(np.int32)
                tp_t = np.sum((pred_t == 1) & (train_y == 1))
                fp_t = np.sum((pred_t == 1) & (train_y == 0))
                fn_t = np.sum((pred_t == 0) & (train_y == 1))
                p_t = tp_t / float(tp_t + fp_t) if (tp_t + fp_t) > 0 else 0.0
                r_t = tp_t / float(tp_t + fn_t) if (tp_t + fn_t) > 0 else 0.0
                f1_t = (2 * p_t * r_t) / (p_t + r_t) if (p_t + r_t) > 0 else 0.0
                if f1_t > best_f1:
                    best_f1 = f1_t
                    best_t = float(t)

            val_preds = (scores[val_idx] >= best_t).astype(np.int32)
            fold_accs.append(accuracy_score(labels[val_idx], val_preds))

        preds_arr = (scores >= calibrated_thresh).astype(np.int32)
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