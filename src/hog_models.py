import time
import warnings
from typing import Dict, Optional, Tuple
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, StratifiedGroupKFold, cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

from configs.params import HOG_PARAMS, SVM_PARAM_GRID, AUG_ROTATION_ANGLES, RANDOM_SEED, ROOT_DIR
from src.hsv_contour import extract_hsv_patch_artifacts

warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

MODELS_DIR = ROOT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


class HOGFeatureExtractor:
    def __init__(self):
        self.hog = cv2.HOGDescriptor(
            HOG_PARAMS["_winSize"],
            HOG_PARAMS["_blockSize"],
            HOG_PARAMS["_blockStride"],
            HOG_PARAMS["_cellSize"],
            HOG_PARAMS["_nbins"]
        )
        self.clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))

    def extract_single(self, patch_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(patch_bgr, HOG_PARAMS["_winSize"])
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        gray_eq = self.clahe.apply(gray)

        hog_vec = self.hog.compute(gray_eq).flatten()
        hsv, _, _, hsv_cnt_vec = extract_hsv_patch_artifacts(resized)

        total_px = float(resized.shape[0] * resized.shape[1])
        h_hist = cv2.calcHist([hsv], [0], None, [18], [0, 180]).flatten() / total_px
        s_hist = cv2.calcHist([hsv], [1], None, [8], [0, 256]).flatten() / total_px
        v_hist = cv2.calcHist([hsv], [2], None, [8], [0, 256]).flatten() / total_px

        return np.concatenate([hog_vec, hsv_cnt_vec, h_hist, s_hist, v_hist]).astype(np.float32)

    def extract_batch(self, patches: np.ndarray) -> np.ndarray:
        return np.array([self.extract_single(p) for p in patches], dtype=np.float32)


_BUNDLE_CACHE: Dict[str, dict] = {}
_EXTRACTOR_SINGLETON: Optional[HOGFeatureExtractor] = None
_AUG_VARIANTS_PER_SAMPLE = 2 + len(AUG_ROTATION_ANGLES)


def _get_extractor() -> HOGFeatureExtractor:
    global _EXTRACTOR_SINGLETON
    if _EXTRACTOR_SINGLETON is None:
        _EXTRACTOR_SINGLETON = HOGFeatureExtractor()
    return _EXTRACTOR_SINGLETON


def clear_model_cache() -> None:
    """Eğitim sonrası veya bellek temizliğinde önbellekteki modelleri temizler."""
    _BUNDLE_CACHE.clear()


def augment_training_patches(
    X_patches: np.ndarray, y_labels: np.ndarray
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Sadece eğitim kümesine yatay çevirme (Flip) ve ±12° kenar bozulmasız döndürme uygular.
    Çapraz doğrulamada veri sızıntısını (data leakage) önlemek için her orijinal örnek ve
    çoğaltılmış kopyalarına aynı grup kimliğini (groups) atar.
    """
    aug_X, aug_y, groups = [], [], []
    h, w = X_patches.shape[1:3]
    center = (w // 2, h // 2)
    rot_mats = [cv2.getRotationMatrix2D(center, float(ang), 1.0) for ang in AUG_ROTATION_ANGLES]

    for idx, (img, lbl) in enumerate(zip(X_patches, y_labels)):
        flipped = cv2.flip(img, 1)
        rot_imgs = [
            cv2.warpAffine(img, M_rot, (w, h), borderMode=cv2.BORDER_REPLICATE)
            for M_rot in rot_mats
        ]
        variants = [img, flipped] + rot_imgs
        aug_X.extend(variants)
        aug_y.extend([lbl] * len(variants))
        groups.extend([idx] * len(variants))

    return (
        np.array(aug_X, dtype=np.uint8),
        np.array(aug_y, dtype=np.int32),
        np.array(groups, dtype=np.int32)
    )


def train_and_evaluate_models(
    X_train_patches: np.ndarray,
    y_train: np.ndarray,
    X_test_patches: np.ndarray,
    y_test: np.ndarray,
    task_name: str = "helmet",
    groups: Optional[np.ndarray] = None
) -> pd.DataFrame:
    extractor = _get_extractor()

    print(f"[{task_name.upper()}] Öznitelikler çıkarılıyor...")
    X_train_feat = extractor.extract_batch(X_train_patches)

    # Test kümesi öznitelik çıkarım süresini FPS hesabına dahil etmek için ölç
    t_feat_start = time.perf_counter()
    X_test_feat = extractor.extract_batch(X_test_patches)
    feat_time = time.perf_counter() - t_feat_start

    if groups is None and not task_name.endswith("_no_aug") and len(X_train_patches) % _AUG_VARIANTS_PER_SAMPLE == 0:
        groups = np.repeat(
            np.arange(len(X_train_patches) // _AUG_VARIANTS_PER_SAMPLE, dtype=np.int32),
            _AUG_VARIANTS_PER_SAMPLE
        )

    if groups is not None:
        cv_splitter = StratifiedGroupKFold(n_splits=5)
        grid_cv = StratifiedGroupKFold(n_splits=3)
    else:
        cv_splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
        grid_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=RANDOM_SEED)

    print(f"[{task_name.upper()}] GridSearchCV ile SVM hiperparametre optimizasyonu yapılıyor...")
    svm_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", SVC(probability=False, cache_size=1000, max_iter=2500, random_state=RANDOM_SEED))
    ])
    pipe_param_grid = {
        (k if k.startswith("clf__") else f"clf__{k}"): v
        for k, v in SVM_PARAM_GRID.items()
    }
    grid = GridSearchCV(svm_pipe, pipe_param_grid, cv=grid_cv, scoring="f1", n_jobs=-1)
    grid.fit(X_train_feat, y_train, groups=groups)

    best_params_clean = {k.replace("clf__", ""): v for k, v in grid.best_params_.items()}
    best_c = best_params_clean["C"]
    best_kernel = best_params_clean["kernel"]
    best_gamma = best_params_clean.get("gamma", "scale")
    print(f"En İyi SVM Parametreleri: C={best_c}, kernel={best_kernel}, gamma={best_gamma}")

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)
    X_test_scaled = scaler.transform(X_test_feat)

    # CV içinde probability=False kullanarak gereksiz iç Platt scaling eğitimini atla
    rf = RandomForestClassifier(n_estimators=150, max_depth=16, random_state=RANDOM_SEED, n_jobs=-1)
    knn = KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    candidates = [
        (
            f"HOG+HSV + SVM ({best_kernel}, C={best_c})",
            SVC(C=best_c, kernel=best_kernel, gamma=best_gamma, probability=True, cache_size=1000, random_state=RANDOM_SEED),
            SVC(C=best_c, kernel=best_kernel, gamma=best_gamma, probability=False, cache_size=1000, random_state=RANDOM_SEED),
        ),
        ("HOG+HSV + Random Forest", rf, rf),
        ("HOG+HSV + k-NN (k=5)", knn, knn),
    ]

    results_list = []
    best_f1 = -1.0
    best_model_obj = None

    for model_name, model, cv_clf in candidates:
        fold_pipe = Pipeline([("scaler", StandardScaler()), ("clf", cv_clf)])
        cv_scores = cross_val_score(
            fold_pipe, X_train_feat, y_train, cv=cv_splitter, groups=groups, scoring="accuracy", n_jobs=-1
        )
        model.fit(X_train_scaled, y_train)

        t_pred_start = time.perf_counter()
        y_pred = model.predict(X_test_scaled)
        pred_time = time.perf_counter() - t_pred_start

        total_infer_time = max(1e-6, feat_time + pred_time)
        fps = len(X_test_patches) / total_infer_time

        y_prob = model.predict_proba(X_test_scaled)[:, 1]
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        f1 = f1_score(y_test, y_pred, zero_division=0)

        if f1 > best_f1:
            best_f1 = f1
            best_model_obj = model

        results_list.append({
            "Task": task_name,
            "Algorithm": model_name,
            "CV_Mean_Acc": round(float(cv_scores.mean()), 4),
            "CV_Std_Acc": round(float(cv_scores.std()), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
            "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
            "F1_Score": round(float(f1), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
            "FPS": round(float(fps), 1)
        })

    save_path = MODELS_DIR / f"{task_name}_best_pipeline.joblib"
    bundle_data = {
        "task": task_name,
        "scaler": scaler,
        "model": best_model_obj,
        "best_params": best_params_clean,
        "test_f1": best_f1
    }
    joblib.dump(bundle_data, save_path)
    _BUNDLE_CACHE[task_name] = bundle_data
    print(f"[{task_name.upper()}] Eğitilmiş model kaydedildi -> {save_path}")

    return pd.DataFrame(results_list)


def predict_single_patch(patch_bgr: np.ndarray, task_name: str = "helmet") -> Tuple[int, float]:
    extractor = _get_extractor()

    if task_name not in _BUNDLE_CACHE:
        model_path = MODELS_DIR / f"{task_name}_best_pipeline.joblib"
        if not model_path.exists():
            raise FileNotFoundError(f"Eğitilmiş model bulunamadı: {model_path}")
        _BUNDLE_CACHE[task_name] = joblib.load(model_path)

    bundle = _BUNDLE_CACHE[task_name]
    feat = extractor.extract_single(patch_bgr).reshape(1, -1)
    feat_scaled = bundle["scaler"].transform(feat)

    pred = int(bundle["model"].predict(feat_scaled)[0])
    prob = float(bundle["model"].predict_proba(feat_scaled)[0, 1])
    return pred, prob
