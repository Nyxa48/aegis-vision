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
    SH17 veri setini okurken sınıf kaymasını önlemek için önce metin tabanlı
    Pascal VOC (.xml) etiketlerini okur ve YOLO (.txt) ID haritasını otomatik doğrular.
    """

    def __init__(self, sh17_root: Path):
        self.root = sh17_root
        self.img_dir = self.root / "images"
        self.yolo_dir = self.root / "labels"
        self.voc_dir = self.root / "voc_labels"

        self.corrupted_files: List[str] = []
        self.discarded_small_boxes: int = 0
        self.verified_id_map: Dict[int, str] = self._build_verified_id_map()

    def _build_verified_id_map(self) -> Dict[int, str]:
        """
        Veri seti klasöründe classes.txt veya yaml varsa okur; yoksa XML ve TXT
        kutularını eşleştirerek gerçek YOLO ID -> Sınıf İsmi tablosunu çıkarır.
        """
        id_map = dict(SH17_CLASSES)

        # 1. classes.txt kontrolü
        for candidate in [self.root / "classes.txt", self.yolo_dir / "classes.txt"]:
            if candidate.exists():
                with open(candidate, "r", encoding="utf-8") as f:
                    lines = [line.strip().lower() for line in f if line.strip()]
                if len(lines) >= 15:
                    return {i: name for i, name in enumerate(lines)}

        # 2. XML ve TXT kutu koordinatlarını eşleştirerek gerçek ID'leri bul
        if self.voc_dir.exists() and self.yolo_dir.exists():
            xml_samples = sorted(self.voc_dir.glob("*.xml"))[:150]
            discovered: Dict[int, str] = {}
            for xml_path in xml_samples:
                txt_path = self.yolo_dir / f"{xml_path.stem}.txt"
                if not txt_path.exists():
                    continue
                try:
                    tree = ET.parse(xml_path)
                    root = tree.getroot()
                    size_node = root.find("size")
                    if size_node is None:
                        continue
                    w = float(size_node.findtext("width", "0"))
                    h = float(size_node.findtext("height", "0"))
                    if w <= 0 or h <= 0:
                        continue

                    xml_objs = []
                    for obj in root.findall("object"):
                        cname = obj.findtext("name", "").strip().lower()
                        b = obj.find("bndbox")
                        if b is not None:
                            box = (
                                float(b.findtext("xmin", "0")),
                                float(b.findtext("ymin", "0")),
                                float(b.findtext("xmax", "0")),
                                float(b.findtext("ymax", "0"))
                            )
                            xml_objs.append((cname, box))

                    with open(txt_path, "r", encoding="utf-8") as f:
                        for line in f:
                            parts = line.strip().split()
                            if len(parts) < 5:
                                continue
                            cid = int(parts[0])
                            if cid in discovered:
                                continue
                            xc, yc, bw, bh = map(float, parts[1:5])
                            t_box = (
                                (xc - bw / 2.0) * w,
                                (yc - bh / 2.0) * h,
                                (xc + bw / 2.0) * w,
                                (yc + bh / 2.0) * h
                            )
                            for cname, x_box in xml_objs:
                                if compute_iou(
                                    (int(t_box[0]), int(t_box[1]), int(t_box[2]), int(t_box[3])),
                                    (int(x_box[0]), int(x_box[1]), int(x_box[2]), int(x_box[3]))
                                ) > 0.85:
                                    discovered[cid] = cname
                                    break
                except Exception:
                    continue

            if discovered:
                id_map.update(discovered)

        return id_map

    def _find_image_path(self, stem: str) -> Optional[Path]:
        for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
            p = self.img_dir / f"{stem}{ext}"
            if p.exists():
                return p
        return None

    def _parse_annotations(
        self, stem: str, img_w: int, img_h: int, min_box_size: int = MIN_BOX_SIZE
    ) -> List[BoxAnnotation]:
        """
        Önce kesin metin etiketli Pascal VOC (.xml) dosyasını okur;
        yoksa doğrulanmış ID haritasıyla YOLO (.txt) dosyasını okur.
        """
        boxes: List[BoxAnnotation] = []
        xml_path = self.voc_dir / f"{stem}.xml"
        txt_path = self.yolo_dir / f"{stem}.txt"

        if xml_path.exists():
            try:
                tree = ET.parse(xml_path)
                root = tree.getroot()
                for obj in root.findall("object"):
                    cname = obj.findtext("name", "").strip().lower()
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

                    cname = self.verified_id_map.get(cid, f"class_{cid}")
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

    def extract_binary_task_patches(
        self, split_filename: str, task: str = "helmet"
    ) -> Tuple[np.ndarray, np.ndarray]:
        stems = self.load_split_stems(split_filename)
        pos_patches, neg_patches = [], []
        min_sz = TASK_MIN_BOX_SIZE.get(task, MIN_BOX_SIZE)
        self.discarded_small_boxes = 0

        if task == "helmet":
            pos_classes = {"helmet"}
            base_cls = "head"
        elif task == "vest":
            pos_classes = {"safety-vest"}
            base_cls = "person"
        elif task == "mask":
            pos_classes = {"face-mask-medical", "face-guard"}
            base_cls = "face"
        else:
            raise ValueError("task parametresi 'helmet', 'vest' veya 'mask' olmalıdır.")

        for stem in stems:
            img_path = self._find_image_path(stem)
            if img_path is None:
                self.corrupted_files.append(stem)
                continue

            img = cv2.imread(str(img_path))
            if img is None:
                self.corrupted_files.append(str(img_path))
                continue

            h, w = img.shape[:2]
            boxes = self._parse_annotations(stem, w, h, min_box_size=min_sz)

            pos_boxes = [b.coords for b in boxes if b.class_name in pos_classes]
            base_boxes = [b.coords for b in boxes if b.class_name == base_cls]

            for pb in pos_boxes:
                if task == "mask":
                    bw, bh = pb[2] - pb[0], pb[3] - pb[1]
                    x1 = max(0, int(pb[0] - 0.15 * bw))
                    y1 = max(0, int(pb[1] - 0.25 * bh))
                    x2 = min(w, int(pb[2] + 0.15 * bw))
                    y2 = min(h, int(pb[3] + 0.15 * bh))
                    crop = img[y1:y2, x1:x2]
                else:
                    crop = img[pb[1]:pb[3], pb[0]:pb[2]]

                if crop.size > 0:
                    pos_patches.append(cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA))

            for bb in base_boxes:
                has_equipment = any(
                    compute_iou(bb, pb) > OVERLAP_IOU_THRESH or box_overlap_ratio(pb, bb) > 0.30
                    for pb in pos_boxes
                )
                if not has_equipment:
                    if task == "vest":
                        bw, bh = bb[2] - bb[0], bb[3] - bb[1]
                        tx1 = max(0, int(bb[0] + 0.15 * bw))
                        ty1 = max(0, int(bb[1] + 0.22 * bh))
                        tx2 = min(w, int(bb[2] - 0.15 * bw))
                        ty2 = min(h, int(bb[1] + 0.68 * bh))
                        crop = img[ty1:ty2, tx1:tx2]
                    else:
                        crop = img[bb[1]:bb[3], bb[0]:bb[2]]

                    if crop.size > 0 and crop.shape[0] >= min_sz and crop.shape[1] >= min_sz:
                        neg_patches.append(cv2.resize(crop, PATCH_SIZE, interpolation=cv2.INTER_AREA))

        rng = np.random.default_rng(RANDOM_SEED)
        n_pos = min(len(pos_patches), MAX_SAMPLES_PER_CLASS)
        n_neg = min(len(neg_patches), n_pos)

        if len(pos_patches) > n_pos:
            idx_p = rng.choice(len(pos_patches), n_pos, replace=False)
            pos_patches = [pos_patches[i] for i in idx_p]
        if len(neg_patches) > n_neg:
            idx_n = rng.choice(len(neg_patches), n_neg, replace=False)
            neg_patches = [neg_patches[i] for i in idx_n]

        X = np.array(pos_patches + neg_patches, dtype=np.uint8)
        y = np.array([1] * len(pos_patches) + [0] * len(neg_patches), dtype=np.int32)

        perm = rng.permutation(len(X))
        return X[perm], y[perm]