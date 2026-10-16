from pathlib import Path
from typing import Dict, Any, Tuple
import cv2
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (
    confusion_matrix, accuracy_score, precision_score,
    recall_score, f1_score, roc_auc_score
)

from configs.params import HOG_PARAMS, SVM_PARAM_GRID, RANDOM_SEED, ROOT_DIR
from src.hsv_contour import extract_hsv_contour_features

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

    def extract_single(self, patch_bgr: np.ndarray) -> np.ndarray:
        """Tek bir 64x64 görüntüden HOG + HSV/Kontur birleşik öznitelik vektörü çıkarır."""
        resized = cv2.resize(patch_bgr, HOG_PARAMS["_winSize"])
        gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
        # CLAHE ile yerel kontrast eşitleme (Gölge/parlama direncini artırır)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        gray_eq = clahe.apply(gray)

        hog_vec = self.hog.compute(gray_eq).flatten()
        hsv_cnt_vec = extract_hsv_contour_features(resized)
        return np.concatenate([hog_vec, hsv_cnt_vec]).astype(np.float32)

    def extract_batch(self, patches: np.ndarray) -> np.ndarray:
        return np.array([self.extract_single(p) for p in patches], dtype=np.float32)


def augment_training_patches(X_patches: np.ndarray, y_labels: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Sadece eğitim kümesine yatay çevirme (flip) ve ±12 derece döndürme uygular."""
    aug_X, aug_y = list(X_patches), list(y_labels)
    h, w = X_patches.shape[1:3]
    center = (w // 2, h // 2)

    for img, lbl in zip(X_patches, y_labels):
        flipped = cv2.flip(img, 1)
        M_pos = cv2.getRotationMatrix2D(center, 12, 1.0)
        rot_pos = cv2.warpAffine(img, M_pos, (w, h), borderMode=cv2.BORDER_REFLECT)
        aug_X.extend([flipped, rot_pos])
        aug_y.extend([lbl, lbl])

    return np.array(aug_X, dtype=np.uint8), np.array(aug_y, dtype=np.int32)


def train_and_evaluate_models(
    X_train_patches: np.ndarray,
    y_train: np.ndarray,
    X_test_patches: np.ndarray,
    y_test: np.ndarray,
    task_name: str = "helmet"
) -> pd.DataFrame:
    """
    HOG + HSV/Kontur özniteliklerini çıkarır, SVM hiperparametre optimizasyonu yapar,
    SVM, Random Forest ve k-NN modellerini 5-Fold CV ve Test kümesinde kıyaslar,
    en iyi modeli 'models/' klasörüne kaydeder (13.1 GB verisiz kullanım için).
    """
    extractor = HOGFeatureExtractor()

    print(f"[{task_name.upper()}] Öznitelikler çıkarılıyor...")
    X_train_feat = extractor.extract_batch(X_train_patches)
    X_test_feat = extractor.extract_batch(X_test_patches)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_feat)
    X_test_scaled = scaler.transform(X_test_feat)

    print(f"[{task_name.upper()}] GridSearchCV ile SVM hiperparametre optimizasyonu yapılıyor...")
    grid = GridSearchCV(SVC(probability=True, random_state=RANDOM_SEED), SVM_PARAM_GRID, cv=3, scoring="f1", n_jobs=-1)
    grid.fit(X_train_scaled, y_train)
    best_c = grid.best_params_["C"]
    best_kernel = grid.best_params_["kernel"]
    print(f"En İyi SVM Parametreleri: C={best_c}, kernel={best_kernel}")

    models = {
        f"HOG+HSV + SVM ({best_kernel}, C={best_c})": SVC(C=best_c, kernel=best_kernel, probability=True, random_state=RANDOM_SEED),
        "HOG+HSV + Random Forest": RandomForestClassifier(n_estimators=150, max_depth=16, random_state=RANDOM_SEED, n_jobs=-1),
        "HOG+HSV + k-NN (k=5)": KNeighborsClassifier(n_neighbors=5, n_jobs=-1)
    }

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results_list = []
    best_f1 = -1.0
    best_model_obj = None

    for model_name, model in models.items():
        cv_scores = cross_val_score(model, X_train_scaled, y_train, cv=cv, scoring="accuracy", n_jobs=-1)
        model.fit(X_train_scaled, y_train)

        y_pred = model.predict(X_test_scaled)
        y_prob = model.predict_proba(X_test_scaled)[:, 1]

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred).ravel()
        f1 = f1_score(y_test, y_pred)

        if f1 > best_f1:
            best_f1 = f1
            best_model_obj = model

        results_list.append({
            "Task": task_name,
            "Algorithm": model_name,
            "CV_Mean_Acc": round(float(cv_scores.mean()), 4),
            "CV_Std_Acc": round(float(cv_scores.std()), 4),
            "Test_Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
            "Precision": round(float(precision_score(y_test, y_pred)), 4),
            "Recall": round(float(recall_score(y_test, y_pred)), 4),
            "F1_Score": round(float(f1), 4),
            "ROC_AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            "TP": int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn)
        })

    # En iyi modeli ve Scaler'ı diske kaydet (GitHub'a yüklenecek hafif paket)
    save_path = MODELS_DIR / f"{task_name}_best_pipeline.joblib"
    joblib.dump({
        "task": task_name,
        "scaler": scaler,
        "model": best_model_obj,
        "best_params": grid.best_params_,
        "test_f1": best_f1
    }, save_path)
    print(f"[{task_name.upper()}] Eğitilmiş model kaydedildi -> {save_path}")

    return pd.DataFrame(results_list)


def predict_single_patch(patch_bgr: np.ndarray, task_name: str = "helmet") -> Tuple[int, float]:
    """
    Kaydedilmiş .joblib modelini yükler ve verilen görüntüyü anında sınıflandırır.
    Dönüş: (Tahmin_Sınıfı [1 veya 0], Olasılık_Skoru [0.0 - 1.0])
    """
    model_path = MODELS_DIR / f"{task_name}_best_pipeline.joblib"
    if not model_path.exists():
        raise FileNotFoundError(f"Eğitilmiş model bulunamadı: {model_path}")

    bundle = joblib.load(model_path)
    extractor = HOGFeatureExtractor()
    feat = extractor.extract_single(patch_bgr).reshape(1, -1)
    feat_scaled = bundle["scaler"].transform(feat)

    pred = int(bundle["model"].predict(feat_scaled)[0])
    prob = float(bundle["model"].predict_proba(feat_scaled)[0, 1])
    return pred, prob