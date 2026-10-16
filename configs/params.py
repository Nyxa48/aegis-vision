from pathlib import Path
import numpy as np

# 1. DİZİN YOLLARI
ROOT_DIR = Path(__file__).resolve().parent.parent
SH17_DIR = ROOT_DIR / "data" / "raw" / "sh17"
PROCESSED_DIR = ROOT_DIR / "data" / "processed"
RESULTS_DIR = ROOT_DIR / "results"

# 2. SH17 ORİJİNAL SINIF HARİTASI (17 Sınıf)
SH17_CLASSES = {
    0: "person",
    1: "head",
    2: "face",
    3: "glasses",
    4: "face-mask-medical",
    5: "face-guard",
    6: "ear",
    7: "earmuffs",
    8: "hands",
    9: "gloves",
    10: "foot",
    11: "shoes",
    12: "safety-vest",
    13: "tools",
    14: "helmet",
    15: "medical-suit",
    16: "safety-suit"
}

# Ters arama (isimden ID'ye)
CLASS_NAME_TO_ID = {v: k for k, v in SH17_CLASSES.items()}

# 3. ÖN İŞLEME VE FİLTRELEME PARAMETRELERİ
MIN_BOX_SIZE = 24          # 24x24 pikselden küçük kutular (uç değer/gürültü) elenir
PATCH_SIZE = (64, 64)      # HOG ve HSV/Kontur için standart kırpma boyutu
OVERLAP_IOU_THRESH = 0.15  # Kafa üzerinde baret / yüz üzerinde maske eşleşme eşiği
RANDOM_SEED = 42
MAX_SAMPLES_PER_CLASS = 1200  # Klasik ML'de sınıf dengesini korumak için üst sınır

# 4. HSV RENK MASKELEME ARALIKLARI (OpenCV: H: 0-179, S: 0-255, V: 0-255)
PPE_HSV_RANGES = {
    "yellow_green": (np.array([20, 90, 90]), np.array([45, 255, 255])),
    "orange":       (np.array([8, 110, 100]), np.array([19, 255, 255])),
    "red_low":      (np.array([0, 110, 90]), np.array([8, 255, 255])),
    "red_high":     (np.array([165, 110, 90]), np.array([179, 255, 255])),
    "blue":         (np.array([95, 90, 80]), np.array([135, 255, 255])),
    "white":        (np.array([0, 0, 195]), np.array([179, 45, 255]))
}

# 5. HOG ÖZNİTELİK ÇIKARIM PARAMETRELERİ
HOG_PARAMS = {
    "_winSize": (64, 64),
    "_blockSize": (16, 16),
    "_blockStride": (8, 8),
    "_cellSize": (8, 8),
    "_nbins": 9
}

# 6. HİPERPARAMETRE ARAMA UZAYI (GridSearchCV)
SVM_PARAM_GRID = {
    "C": [0.1, 1.0, 10.0],
    "kernel": ["linear", "rbf"]
}