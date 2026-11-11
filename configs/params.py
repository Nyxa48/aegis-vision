from pathlib import Path
import numpy as np

# 1. DİZİN YOLLARI
ROOT_DIR = Path(__file__).resolve().parent.parent
SH17_DIR = ROOT_DIR / "data" / "raw" / "sh17"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

# 2. SH17 DOĞRULANMIŞ YOLO (.txt) SINIF HARİTASI (0: person + 1-16 Alfabetik Sıra)
SH17_CLASSES = {
    0: "person",
    1: "ear",
    2: "ear-mufs",
    3: "face",
    4: "face-guard",
    5: "face-mask-medical",
    6: "foot",
    7: "tools",
    8: "glasses",
    9: "gloves",
    10: "hands",
    11: "head",
    12: "helmet",
    13: "medical-suit",
    14: "shoes",
    15: "safety-suit",
    16: "safety-vest"
}

CLASS_NAME_TO_ID = {v: k for k, v in SH17_CLASSES.items()}

# 3. ÖN İŞLEME VE FİLTRELEME PARAMETRELERİ
MIN_BOX_SIZE = 24
TASK_MIN_BOX_SIZE = {
    "helmet": 22,  # Baş ve İşitme Koruması (helmet, ear-mufs vs head)
    "vest": 24,    # Gövde Koruması (safety-vest, safety-suit, medical-suit vs person torso)
    "mask": 14     # Yüz, Göz ve Solunum Koruması (face-mask, face-guard, glasses vs face)
}
PATCH_SIZE = (64, 64)
OVERLAP_IOU_THRESH = 0.12
RANDOM_SEED = 42
MAX_SAMPLES_PER_CLASS = 1200

# 4. HSV RENK MASKELEME ARALIKLARI (Sarı/Yeşil, Turuncu, Kırmızı, Mavi, Beyaz Önlük/Baret)
PPE_HSV_RANGES = {
    "yellow_green": (np.array([20, 95, 95]), np.array([45, 255, 255])),
    "orange":       (np.array([8, 125, 115]), np.array([19, 255, 255])),
    "red_low":      (np.array([0, 110, 90]), np.array([8, 255, 255])),
    "red_high":     (np.array([165, 110, 90]), np.array([179, 255, 255])),
    "blue":         (np.array([95, 90, 80]), np.array([135, 255, 255])),
    "white":        (np.array([0, 0, 205]), np.array([179, 38, 255]))
}

# 5. HOG ÖZNİTELİK ÇIKARIM PARAMETRELERİ
HOG_PARAMS = {
    "_winSize": (64, 64),
    "_blockSize": (16, 16),
    "_blockStride": (8, 8),
    "_cellSize": (8, 8),
    "_nbins": 9
}

# 6. VERİ ÇOĞALTMA (AUGMENTATION) VE HİPERPARAMETRE ARAMA UZAYI (GridSearchCV)
AUG_ROTATION_ANGLES = (-12, 12)

SVM_PARAM_GRID = {
    "C": [1.0, 5.0, 10.0, 20.0],
    "kernel": ["linear", "rbf"],
    "gamma": ["scale"]
}
