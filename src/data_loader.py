from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Tuple, Optional
import xml.etree.ElementTree as ET
import cv2
import numpy as np
import pandas as pd

from configs.params import (
    SH17_CLASSES,
    CLASS_NAME_TO_ID,
    MIN_BOX_SIZE,
    TASK_MIN_BOX_SIZE,
    PATCH_SIZE,
    OVERLAP_IOU_THRESH,
    MAX_SAMPLES_PER_CLASS,
    RANDOM_SEED
)


@dataclass
class BoxAnnotation:
    class_id: int
    class_name: str
    xmin: int
    ymin: int
    xmax: int
    ymax: int

    @property
    def width(self) -> int:
        return max(0, self.xmax - self.xmin)

    @property
    def height(self) -> int:
        return max(0, self.ymax - self.ymin)

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def coords(self) -> Tuple[int, int, int, int]:
        return (self.xmin, self.ymin, self.xmax, self.ymax)


def compute_iou(boxA: Tuple[int, int, int, int], boxB: Tuple[int, int, int, int]) -> float:
    xA = max(boxA[0], boxB[0])
    yA = max(boxA[1], boxB[1])
    xB = min(boxA[2], boxB[2])
    yB = min(boxA[3], boxB[3])

    inter_w = max(0, xB - xA)
    inter_h = max(0, yB - yA)
    inter_area = inter_w * inter_h
    if inter_area == 0:
        return 0.0

    areaA = (boxA[2] - boxA[0]) * (boxA[3] - boxA[1])
    areaB = (boxB[2] - boxB[0]) * (boxB[3] - boxB[1])
    union_area = float(areaA + areaB - inter_area)
    return inter_area / union_area if union_area > 0 else 0.0


def box_overlap_ratio(inner_box: Tuple[int, int, int, int], outer_box: Tuple[int, int, int, int]) -> float:
    xA = max(inner_box[0], outer_box[0])
    yA = max(inner_box[1], outer_box[1])
    xB = min(inner_box[2], outer_box[2])
    yB = min(inner_box[3], outer_box[3])

    inter_area = max(0, xB - xA) * max(0, yB - yA)
    inner_area = max(1, (inner_box[2] - inner_box[0]) * (inner_box[3] - inner_box[1]))
    return float(inter_area) / float(inner_area)


class SH17DataLoader:
    """
    SH17 veri setini çok ortamlı (İnşaat, Atölye, Üretim, Laboratuvar)
    3 Bölgesel KKD görevine göre okur:
    1) helmet : Baş Koruması (helmet, ear-mufs vs korumasız head)
    2) vest   : Gövde Koruması (safety-vest, safety-suit, medical-suit vs korumasız gövde)
    3) mask   : Yüz/Göz Koruması (face-mask-medical, face-guard, glasses vs korumasız face)
    """

    def __init__(self, sh17_root: Path):
        self.root = sh17_root
        self.img_dir = self.root / "images"
        self.yolo_dir = self.root / "labels"
        self.voc_dir = self.root / "voc_labels"

        self.corrupted_files: List[str] = []
        self.discarded_small_boxes: int = 0

    def _find_image_path(self, stem: str) -> Optional[Path]:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            p = self.img_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    def _parse_annotations(
        self, stem: str, img_w: int = 0, img_h: int = 0, min_box_size: int = MIN_BOX_SIZE
    ) -> List[BoxAnnotation]:
        boxes: List[BoxAnnotation] = []
        xml_path = self.voc_dir / f"{stem}.xml"
        txt_path = self.yolo_dir / f"{stem}.txt"

        if xml_path.exists():
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                if img_w <= 0 or img_h <= 0:
                    sz = root.find("size")
                    if sz is not None:
                        img_w = int(float(sz.findtext("width", "0")))
                        img_h = int(float(sz.findtext("height", "0")))
                if img_w <= 0:
                    img_w = 99999
                if img_h <= 0:
                    img_h = 99999
                for obj in root.findall("object"):
                    cname = obj.findtext("name", "").strip().lower()
                    if cname == "earmuffs":
                        cname = "ear-mufs"
                    b = obj.find("bndbox")
                    if b is None:
                        continue
                    xmin = max(0, int(float(b.findtext("xmin", "0"))))
                    ymin = max(0, int(float(b.findtext("ymin", "0"))))
                    xmax = min(img_w, int(float(b.findtext("xmax", "0"))))
                    ymax = min(img_h, int(float(b.findtext("ymax", "0"))))

                    if (xmax - xmin) < min_box_size or (ymax - ymin) < min_box_size:
                        self.discarded_small_boxes += 1
                        continue

                    cid = CLASS_NAME_TO_ID.get(cname, -1)
                    boxes.append(
                        BoxAnnotation(
                            class_id=cid,
                            class_name=cname,
                            xmin=xmin,
                            ymin=ymin,
                            xmax=xmax,
                            ymax=ymax
                        )
                    )
                if boxes:
                    return boxes
            except Exception:
                self.corrupted_files.append(str(xml_path))

        if txt_path.exists():
            with open(txt_path, "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if len(parts) < 5:
                        continue
                    cid = int(parts[0])
                    xc, yc, bw, bh = map(float, parts[1:5])
                    xmin = max(0, int((xc - bw / 2.0) * img_w))
                    ymin = max(0, int((yc - bh / 2.0) * img_h))
                    xmax = min(img_w, int((xc + bw / 2.0) * img_w))
                    ymax = min(img_h, int((yc + bh / 2.0) * img_h))

                    if (xmax - xmin) < min_box_size or (ymax - ymin) < min_box_size:
                        self.discarded_small_boxes += 1
                        continue

                    cname = SH17_CLASSES.get(cid, f"class_{cid}")
                    boxes.append(
                        BoxAnnotation(
                            class_id=cid,
                            class_name=cname,
                            xmin=xmin,
                            ymin=ymin,
                            xmax=xmax,
                            ymax=ymax
                        )
                    )

        return boxes

    def load_split_stems(self, split_filename: str = "train_files.txt") -> List[str]:
        split_path = self.root / split_filename
        if not split_path.exists():
            raise FileNotFoundError(f"Split dosyası bulunamadı: {split_path}")
        with open(split_path, "r", encoding="utf-8") as f:
            return [Path(line.strip()).stem for line in f if line.strip()]

    def _get_xml_dimensions(self, stem: str) -> Tuple[int, int]:
        xml_path = self.voc_dir / f"{stem}.xml"
        if xml_path.exists():
            try:
                tree = ET.parse(xml_path)
                sz = tree.getroot().find("size")
                if sz is not None:
                    w = int(float(sz.findtext("width", "0")))
                    h = int(float(sz.findtext("height", "0")))
                    if w > 0 and h > 0:
                        return w, h
            except Exception:
                pass
        return 0, 0

    def extract_binary_task_patches(
        self, split_filename: str, task: str = "helmet"
    ) -> Tuple[np.ndarray, np.ndarray]:
        stems = self.load_split_stems(split_filename)
        pos_cands: List[Tuple[str, Tuple[int, int, int, int]]] = []
        neg_cands: List[Tuple[str, Tuple[int, int, int, int]]] = []
        min_sz = TASK_MIN_BOX_SIZE.get(task, MIN_BOX_SIZE)
        self.discarded_small_boxes = 0

        if task == "helmet":
            pos_classes = {"helmet"}
            protecting_classes = {"helmet", "ear-mufs"}
            base_cls = "head"
        elif task == "vest":
            pos_classes = {"safety-vest"}
            protecting_classes = {"safety-vest", "safety-suit", "medical-suit"}
            base_cls = "person"
        elif task == "mask":
            pos_classes = {"face-mask-medical", "face-guard"}
            protecting_classes = {"face-mask-medical", "face-guard", "glasses"}
            base_cls = "face"
        else:
            raise ValueError("task parametresi 'helmet', 'vest' veya 'mask' olmalıdır.")

        for stem in stems:
            boxes = self._parse_annotations(stem, 0, 0, min_box_size=min_sz)
            if not boxes:
                continue
            w = max((b.xmax for b in boxes), default=99999)
            h = max((b.ymax for b in boxes), default=99999)

            pos_boxes = [b.coords for b in boxes if b.class_name in pos_classes]
            prot_boxes = [b.coords for b in boxes if b.class_name in protecting_classes]
            base_boxes = [b.coords for b in boxes if b.class_name == base_cls]

            for pb in pos_boxes:
                if task == "mask":
                    bw, bh = pb[2] - pb[0], pb[3] - pb[1]
                    x1 = max(0, int(pb[0] - 0.15 * bw))
                    y1 = max(0, int(pb[1] - 0.25 * bh))
                    x2 = int(pb[2] + 0.15 * bw)
                    y2 = int(pb[3] + 0.15 * bh)
                    if (x2 - x1) >= min_sz and (y2 - y1) >= min_sz:
                        pos_cands.append((stem, (x1, y1, x2, y2)))
                else:
                    if (pb[2] - pb[0]) >= min_sz and (pb[3] - pb[1]) >= min_sz:
                        pos_cands.append((stem, pb))

            for bb in base_boxes:
                has_equipment = any(
                    compute_iou(bb, pb) > OVERLAP_IOU_THRESH or box_overlap_ratio(pb, bb) > 0.28
                    for pb in prot_boxes
                )
                if not has_equipment:
                    if task == "vest":
                        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                        tx1 = max(0, int(bb[0] + 0.18 * bw))
                        ty1 = max(0, int(bb[1] + 0.24 * bh))
                        tx2 = int(bb[2] - 0.18 * bw)
                        ty2 = int(bb[1] + 0.65 * bh)
                        if (ty2 - ty1) >= min_sz and (tx2 - tx1) >= min_sz:
                            neg_cands.append((stem, (tx1, ty1, tx2, ty2)))
                    else:
                        if (bb[3] - bb[1]) >= min_sz and (bb[2] - bb[0]) >= min_sz:
                            neg_cands.append((stem, bb))

        rng = np.random.default_rng(RANDOM_SEED)
        n_pos = min(len(pos_cands), MAX_SAMPLES_PER_CLASS)
        n_neg = min(len(neg_cands), n_pos)

        if len(pos_cands) > n_pos:
            idx_p = rng.choice(len(pos_cands), n_pos, replace=False)
            pos_cands = [pos_cands[i] for i in idx_p]
        if len(neg_cands) > n_neg:
            idx_n = rng.choice(len(neg_cands), n_neg, replace=False)
            neg_cands = [neg_cands[i] for i in idx_n]

        reqs_by_stem: Dict[str, List[Tuple[str, int, Tuple[int, int, int, int]]]] = {}
        for i, (s, coords) in enumerate(pos_cands):
            reqs_by_stem.setdefault(s, []).append(("pos", i, coords))
        for i, (s, coords) in enumerate(neg_cands):
            reqs_by_stem.setdefault(s, []).append(("neg", i, coords))

        pos_out: List[Optional[np.ndarray]] = [None] * len(pos_cands)
        neg_out: List[Optional[np.ndarray]] = [None] * len(neg_cands)

        for stem, reqs in reqs_by_stem.items():
            img_path = self._find_image_path(stem)
            if img_path is None:
                self.corrupted_files.append(stem)
                continue
            try:
                img = cv2.imread(str(img_path))
            except Exception:
                self.corrupted_files.append(str(img_path))
                continue
            if img is None:
                self.corrupted_files.append(str(img_path))
                continue
            ih, iw = img.shape[:2]
            for kind, idx, (x1, y1, x2, y2) in reqs:
                crop = img[max(0, y1):min(ih, y2), max(0, x1):min(iw, x2)]
                if crop.size > 0 and crop.shape[0] >= min_sz and crop.shape[1] >= min_sz:
                    patch = cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA)
                    if kind == "pos":
                        pos_out[idx] = patch
                    else:
                        neg_out[idx] = patch
            del img

        pos_patches = [p for p in pos_out if p is not None]
        neg_patches = [p for p in neg_out if p is not None]

        X = np.array(pos_patches + neg_patches, dtype=np.uint8)
        y = np.array([1] * len(pos_patches) + [0] * len(neg_patches), dtype=np.int32)

        perm = rng.permutation(len(X))
        return X[perm], y[perm]