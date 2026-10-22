import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

import cv2
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from configs.params import RESULTS_DIR, PROCESSED_DIR, SH17_DIR
from src.data_loader import SH17DataLoader
from src.hsv_contour import create_combined_ppe_mask, extract_hsv_contour_features

plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")
plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.size"] = 10
plt.rcParams["axes.edgecolor"] = "#cccccc"
plt.rcParams["axes.linewidth"] = 0.8

FIGURES_DIR = RESULTS_DIR / "figures"
DEMO_DIR = ROOT_DIR / "demo_images"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)
DEMO_DIR.mkdir(parents=True, exist_ok=True)

TASK_LABELS_TR = {
    "helmet": ("Baret Tespiti (Helmet vs Head)", "Baret Yok (0)", "Baret Takılı (1)"),
    "vest": ("Koruyucu Yelek Tespiti (Vest vs Torso)", "Yelek Yok (0)", "Yelek Takılı (1)"),
    "mask": ("Yüz Koruyucu / Maske Tespiti (Mask vs Face)", "Maske Yok (0)", "Maske Takılı (1)")
}

FEATURE_LABELS_TR = {
    "Area": "Kontur Alanı (Area)",
    "Perimeter": "Kontur Çevresi (Perimeter)",
    "AspectRatio": "En/Boy Oranı (Aspect Ratio)",
    "Extent": "Doluluk Oranı (Extent)",
    "Solidity": "Bütünsellik / Dışbükeylik (Solidity)",
    "Circularity": "Dairesellik (Circularity)",
    "PPE_Color_Ratio": "KKD Renk Oranı (HSV Mask Ratio)",
    "Mean_Saturation": "Ortalama Doygunluk (HSV Saturation)",
    "Mean_Value": "Ortalama Parlaklık (HSV Value)",
    "Target": "Hedef Sınıf (1: Takılı, 0: Yok)"
}


def plot_1_algorithm_comparison_dashboard():
    """
    Görev bazında (Baret, Yelek, Maske) tüm algoritmaların Accuracy, Precision,
    Recall, F1-Score ve ROC-AUC değerlerini yan yana sütun grafiklerle kıyaslar.
    """
    metrics_path = RESULTS_DIR / "model_comparison_metrics.csv"
    if not metrics_path.exists():
        return

    df = pd.read_csv(metrics_path)
    fig, axes = plt.subplots(3, 1, figsize=(14, 15))
    metrics_to_plot = ["Test_Accuracy", "Precision", "Recall", "F1_Score", "ROC_AUC"]
    metric_names_tr = ["Doğruluk (Accuracy)", "Kesinlik (Precision)", "Duyarlılık (Recall)", "F1-Skoru", "ROC-AUC"]

    tasks = [
        ("helmet", ["helmet"]),
        ("vest", ["vest"]),
        ("mask", ["mask", "mask_vs_face_haar"])
    ]

    for ax, (task_key, task_filter) in zip(axes, tasks):
        sub = df[df["Task"].isin(task_filter)].copy()
        if sub.empty:
            continue

        x = np.arange(len(metrics_to_plot))
        width = 0.8 / max(1, len(sub))
        palette = ["#1f77b4", "#2ca02c", "#ff7f0e", "#d62728"]

        for i, (_, row) in enumerate(sub.iterrows()):
            vals = [row[m] if pd.notna(row[m]) else 0.0 for m in metrics_to_plot]
            offset = (i - (len(sub) - 1) / 2.0) * width
            label_With_fps = f"{row['Algorithm']} ({row['FPS']:.0f} FPS)"
            bars = ax.bar(x + offset, vals, width=width * 0.92, label=label_With_fps if 'label_with_fps' in locals() else f"{row['Algorithm']} | Hız: {row['FPS']:.0f} FPS", color=palette[i % len(palette)], edgecolor="black", linewidth=0.6)

            for bar in bars:
                h = bar.get_height()
                if h > 0:
                    ax.text(
                        bar.get_x() + bar.get_width() / 2.0,
                        h + 0.012,
                        f"%{h * 100:.1f}",
                        ha="center", va="bottom", fontsize=8.5, weight="bold"
                    )

        title_tr, _, _ = TASK_LABELS_TR[task_key]
        ax.set_title(f"{title_tr} — Algoritma Performans Kıyaslaması (%20 Test Kümesi)", fontsize=12, weight="bold", pad=10)
        ax.set_xticks(x)
        ax.set_xticklabels(metric_names_tr, fontsize=10, weight="bold")
        ax.set_ylim(0, 1.14)
        ax.set_ylabel("Skor (0.0 - 1.0)", weight="bold")
        ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9.5)

    fig.suptitle("SH17 Veri Seti: Klasik Makine Öğrenmesi ve Görüntü İşleme Modelleri Karşılaştırması", fontsize=15, weight="bold", y=0.99)
    plt.tight_layout()
    out_path = FIGURES_DIR / "1_algoritma_performans_kiyaslamasi.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[1/6] Algoritma karşılaştırma panosu kaydedildi -> {out_path}")


def plot_2_augmentation_impact():
    """
    Veri çoğaltma (Data Augmentation: Flip + Rotation) öncesi ve sonrası
    5-Fold Cross-Validation Doğruluğunu ve Test F1-Skorunu standart sapma çubuklarıyla gösterir.
    """
    metrics_path = RESULTS_DIR / "model_comparison_metrics.csv"
    if not metrics_path.exists():
        return

    df = pd.read_csv(metrics_path)
    svm_df = df[df["Algorithm"].str.contains("SVM", na=False)].copy()
    if svm_df.empty:
        return

    tasks = ["helmet", "vest", "mask"]
    task_titles = ["Baret (Helmet)", "Koruyucu Yelek (Vest)", "Maske (Mask)"]

    before_cv, after_cv = [], []
    before_std, after_std = [], []
    before_f1, after_f1 = [], []

    for t in tasks:
        row_no = svm_df[svm_df["Task"] == f"{t}_no_aug"]
        row_aug = svm_df[svm_df["Task"] == t]
        if not row_no.empty and not row_aug.empty:
            before_cv.append(float(row_no.iloc[0]["CV_Mean_Acc"]))
            after_cv.append(float(row_aug.iloc[0]["CV_Mean_Acc"]))
            before_std.append(float(row_no.iloc[0]["CV_Std_Acc"]))
            after_std.append(float(row_aug.iloc[0]["CV_Std_Acc"]))
            before_f1.append(float(row_no.iloc[0]["F1_Score"]))
            after_f1.append(float(row_aug.iloc[0]["F1_Score"]))

    if not before_cv:
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5.5))
    x = np.arange(len(tasks))
    w = 0.35

    b1 = ax1.bar(x - w / 2, before_cv, w, yerr=before_std, capsize=5, label="Augmentation Öncesi (Ham Eğitim Kümesi)", color="#7f8c8d", edgecolor="black")
    b2 = ax1.bar(x + w / 2, after_cv, w, yerr=after_std, capsize=5, label="Augmentation Sonrası (Flip + ±12° Döndürme)", color="#27ae60", edgecolor="black")
    ax1.set_title("5-Katlı Çapraz Doğrulama (5-Fold CV) Doğruluğu ± Std Sapma", fontsize=11, weight="bold")
    ax1.set_xticks(x)
    ax1.set_xticklabels(task_titles, weight="bold")
    ax1.set_ylim(0.70, 1.05)
    ax1.set_ylabel("CV Doğruluk Oranı (Accuracy)", weight="bold")
    ax1.legend(loc="lower right")

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.018, f"%{h * 100:.2f}", ha="center", va="bottom", fontsize=9, weight="bold")

    b3 = ax2.bar(x - w / 2, before_f1, w, label="Augmentation Öncesi Test F1-Skoru", color="#95a5a6", edgecolor="black")
    b4 = ax2.bar(x + w / 2, after_f1, w, label="Augmentation Sonrası Test F1-Skoru", color="#2980b9", edgecolor="black")
    ax2.set_title("Görülmemiş %20 Test Kümesi Üzerinde F1-Skoru Değişimi", fontsize=11, weight="bold")
    ax2.set_xticks(x)
    ax2.set_xticklabels(task_titles, weight="bold")
    ax2.set_ylim(0.70, 1.05)
    ax2.set_ylabel("Test F1-Skoru", weight="bold")
    ax2.legend(loc="lower right")

    for bars in (b3, b4):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.012, f"%{h * 100:.2f}", ha="center", va="bottom", fontsize=9, weight="bold")

    fig.suptitle("Veri Çoğaltma (Data Augmentation) İşleminin Model Genelleme Başarısına Etkisi (HOG+HSV + SVM)", fontsize=13, weight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "2_veri_cogaltma_etkisi.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[2/6] Veri çoğaltma etki grafiği kaydedildi -> {out_path}")


def plot_3_grouped_confusion_matrices():
    """
    Her görev için modelleri tek bir yan yana panelde toplar.
    Hücre içine hem terim açıklamasını (TN, FP, FN, TP), hem örnek sayısını, hem de sınıf yüzdesini yazar.
    """
    metrics_path = RESULTS_DIR / "model_comparison_metrics.csv"
    if not metrics_path.exists():
        return

    df = pd.read_csv(metrics_path)
    task_groups = {
        "helmet": ["helmet"],
        "vest": ["vest"],
        "mask": ["mask", "mask_vs_face_haar"]
    }

    for task_key, filter_list in task_groups.items():
        sub = df[df["Task"].isin(filter_list)].copy()
        if sub.empty:
            continue

        n_models = len(sub)
        fig, axes = plt.subplots(1, n_models, figsize=(5.2 * n_models, 5.2))
        if n_models == 1:
            axes = [axes]

        title_tr, neg_label, pos_label = TASK_LABELS_TR[task_key]

        for ax, (_, row) in zip(axes, sub.iterrows()):
            tn, fp, fn, tp = int(row["TN"]), int(row["FP"]), int(row["FN"]), int(row["TP"])
            cm = np.array([[tn, fp], [fn, tp]])
            row_sums = cm.sum(axis=1, keepdims=True)
            cm_perc = np.divide(cm, row_sums, out=np.zeros_like(cm, dtype=float), where=row_sums != 0) * 100.0

            cell_titles = np.array([
                ["DOĞRU NEGATİF (TN)\n(Ekipmansızı Doğru Bildi)", "YANLIŞ POZİTİF (FP)\n(Yanlış Alarm)"],
                ["YANLIŞ NEGATİF (FN)\n(İhlali/Ekipmanı Kaçırdı)", "DOĞRU POZİTİF (TP)\n(Ekipmanlıyı Doğru Bildi)"]
            ])

            annot_matrix = np.empty((2, 2), dtype=object)
            for r in range(2):
                for c in range(2):
                    annot_matrix[r, c] = f"{cell_titles[r, c]}\n\n{cm[r, c]} Görsel\n(%{cm_perc[r, c]:.1f})"

            sns.heatmap(
                cm_perc, annot=annot_matrix, fmt="", cmap="Blues", cbar=False,
                xticklabels=[f"Tahmin:\n{neg_label}", f"Tahmin:\n{pos_label}"],
                yticklabels=[f"Gerçek:\n{neg_label}", f"Gerçek:\n{pos_label}"],
                ax=ax, vmin=0, vmax=100,
                annot_kws={"size": 9.5, "weight": "bold"},
                linewidths=1.5, linecolor="black"
            )
            ax.set_title(
                f"{row['Algorithm']}\nAcc: %{row['Test_Accuracy']*100:.1f} | F1: %{row['F1_Score']*100:.1f} | AUC: {row['ROC_AUC']:.3f}",
                fontsize=10.5, weight="bold", pad=10
            )

        fig.suptitle(f"{title_tr} — Karmaşıklık Matrisi (Confusion Matrix) Karşılaştırması", fontsize=14, weight="bold", y=1.03)
        plt.tight_layout()
        out_path = FIGURES_DIR / f"3_confusion_matrix_paneli_{task_key}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[3/6] Açıklamalı Confusion Matrix paneli kaydedildi -> {out_path}")


def plot_4_full_feature_correlation_and_distributions():
    """
    HSV ve Kontur analizinden çıkarılan 9 sayısal özniteliğin kendi aralarındaki ve hedefle olan
    2 boyutlu korelasyon matrisini ve Pozitif/Negatif sınıflar arasındaki ortalama farkını çizer.
    """
    for task_key in ["helmet", "vest", "mask"]:
        csv_path = PROCESSED_DIR / f"{task_key}_hsv_contour_features.csv"
        if not csv_path.exists():
            continue

        df = pd.read_csv(csv_path)
        if df.empty:
            continue

        title_tr, neg_label, pos_label = TASK_LABELS_TR[task_key]
        df_renamed = df.rename(columns=FEATURE_LABELS_TR)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6.5), gridspec_kw={"width_ratios": [1.25, 1.0]})

        # Sol Panel: 10x10 Tam Pearson Korelasyon Matrisi
        corr_matrix = df_renamed.corr()
        sns.heatmap(
            corr_matrix, annot=True, fmt=".2f", cmap="coolwarm", vmin=-1.0, vmax=1.0,
            ax=ax1, cbar_kws={"shrink": 0.8}, annot_kws={"size": 8.5, "weight": "bold"},
            linewidths=0.5
        )
        ax1.set_title("Öznitelikler Arası Tam Korelasyon Matrisi (Pearson r)", fontsize=11.5, weight="bold", pad=10)

        # Sağ Panel: Pozitif vs Negatif Sınıflarda Normalize Öznitelik Ortalamaları
        feature_cols = [c for c in df.columns if c != "Target"]
        df_norm = df.copy()
        for c in feature_cols:
            c_min, c_max = df[c].min(), df[c].max()
            if c_max > c_min:
                df_norm[c] = (df[c] - c_min) / (c_max - c_min)

        means_0 = [df_norm[df_norm["Target"] == 0][c].mean() for c in feature_cols]
        means_1 = [df_norm[df_norm["Target"] == 1][c].mean() for c in feature_cols]
        y_pos = np.arange(len(feature_cols))
        h = 0.38

        ax2.barh(y_pos - h / 2, means_0, height=h, label=neg_label, color="#e74c3c", edgecolor="black")
        ax2.barh(y_pos + h / 2, means_1, height=h, label=pos_label, color="#2ecc71", edgecolor="black")
        ax2.set_yticks(y_pos)
        ax2.set_yticklabels([FEATURE_LABELS_TR.get(c, c) for c in feature_cols], weight="bold")
        ax2.set_xlabel("Normalize Ortalama Değer (0.0 - 1.0 Ölçeği)", weight="bold")
        ax2.set_title("Sınıflara Göre Öznitelik Dağılım Farkları (Ayırt Edicilik)", fontsize=11.5, weight="bold", pad=10)
        ax2.legend(loc="lower right", frameon=True)

        fig.suptitle(f"{title_tr} — HSV Renk ve Kontur Geometrik Öznitelik Analizi (n={len(df)} Örnek)", fontsize=14, weight="bold", y=1.02)
        plt.tight_layout()
        out_path = FIGURES_DIR / f"4_korelasyon_ve_dagilim_{task_key}.png"
        plt.savefig(out_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"[4/6] Tam korelasyon ve sınıf dağılım grafiği kaydedildi -> {out_path}")


def plot_5_hazard_analysis_dashboard():
    """
    Alet kullanımı (tools) ve eksik KKD sayısına göre Potansiyel Tehlike Analizi
    korelasyon matrisini ve tehlike dağılımını görselleştirir.
    """
    hazard_csv = PROCESSED_DIR / "tool_hazard_features.csv"
    if not hazard_csv.exists():
        return

    df = pd.read_csv(hazard_csv)
    if df.empty:
        return

    hazard_labels_tr = {
        "Has_Tool": "El Aleti Kullanımı (Has Tool)",
        "Norm_Tool_Face_Dist": "Alet - Yüz Mesafesi (Normalize)",
        "Norm_Tool_BareHand_Dist": "Alet - Çıplak El Mesafesi",
        "Tool_Area_Ratio": "Alet / İşçi Alan Oranı",
        "Spark_Brightness_Ratio": "HSV Parlama / Kıvılcım Oranı (V>240)",
        "Missing_PPE_Count": "Eksik KKD Sayısı (0 - 4)",
        "Potential_Hazard_Label": "Potansiyel Tehlike Durumu (0/1)"
    }
    df_tr = df.rename(columns=hazard_labels_tr)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6), gridspec_kw={"width_ratios": [1.2, 1.0]})

    sns.heatmap(
        df_tr.corr(), annot=True, fmt=".2f", cmap="YlOrRd", vmin=-0.5, vmax=1.0,
        ax=ax1, annot_kws={"size": 9, "weight": "bold"}, linewidths=0.6
    )
    ax1.set_title("Alet Kullanımı ve Risk Faktörleri Korelasyon Matrisi", fontsize=11.5, weight="bold", pad=10)

    # Sağ Panel: Eksik KKD sayısı ve Alet kullanımına göre Tehlike Oranı
    grouped = df.groupby(["Missing_PPE_Count", "Has_Tool"])["Potential_Hazard_Label"].mean().unstack(fill_value=0) * 100.0
    grouped.columns = ["Alet Yok (Has_Tool=0)", "Alet Kullanıyor (Has_Tool=1)"]
    grouped.plot(kind="bar", ax=ax2, color=["#3498db", "#c0392b"], edgecolor="black", width=0.7)
    ax2.set_title("Eksik Ekipman Sayısı ve Alet Kullanımına Göre Tehlike Oranı (%)", fontsize=11.5, weight="bold", pad=10)
    ax2.set_xlabel("İşçideki Eksik Koruyucu Ekipman (KKD) Sayısı", weight="bold")
    ax2.set_ylabel("Potansiyel Tehlikeli Durum Oranı (%)", weight="bold")
    ax2.set_xticklabels([f"{int(i)} Eksik KKD" for i in grouped.index], rotation=0, weight="bold")
    ax2.set_ylim(0, 115)
    ax2.legend(loc="upper left", frameon=True)

    for container in ax2.containers:
        for bar in container:
            h = bar.get_height()
            if h > 0:
                ax2.text(bar.get_x() + bar.get_width() / 2, h + 1.5, f"%{h:.0f}", ha="center", va="bottom", fontsize=9, weight="bold")

    fig.suptitle(f"SH17 İşçi ve Alet Etkileşimi: Potansiyel Tehlikeli Durum Analizi (Toplam {len(df)} İşçi Analizi)", fontsize=14, weight="bold", y=1.02)
    plt.tight_layout()
    out_path = FIGURES_DIR / "5_potansiyel_tehlike_analizi_ozeti.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[5/6] Potansiyel tehlike analizi panosu kaydedildi -> {out_path}")


def _draw_hog_cell_orientations(gray_img: np.ndarray, cell_size: int = 8) -> np.ndarray:
    """
    64x64 gri görüntü üzerinde 8x8 hücrelerin baskın gradyan yönelimlerini
    gerçek vektör çizgileri olarak çizer (HOG'un ne gördüğünü somutlaştırır).
    """
    h, w = gray_img.shape
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag, ang = cv2.cartToPolar(gx, gy, angleInDegrees=False)

    canvas = cv2.cvtColor( (gray_img * 0.35).astype(np.uint8), cv2.COLOR_GRAY2BGR )
    max_mag = float(np.max(mag)) + 1e-5

    for y in range(0, h, cell_size):
        for x in range(0, w, cell_size):
            cell_m = mag[y:y + cell_size, x:x + cell_size]
            cell_a = ang[y:y + cell_size, x:x + cell_size]
            mean_m = float(np.mean(cell_m)) / max_mag
            if mean_m < 0.08:
                continue

            # Gradyana dik olan kenar yönelimi
            dominant_angle = float(np.mean(cell_a)) + (np.pi / 2.0)
            cx, cy = x + cell_size // 2, y + cell_size // 2
            length = max(2.0, min(cell_size * 0.48, mean_m * cell_size * 1.4))

            dx = int(np.cos(dominant_angle) * length)
            dy = int(np.sin(dominant_angle) * length)
            cv2.line(canvas, (cx - dx, cy - dy), (cx + dx, cy + dy), (0, 255, 255), 1, cv2.LINE_AA)

    return canvas


def _get_real_or_cached_samples() -> dict:
    """
    Önce demo_images/ içinde kayıtlı gerçek örnek var mı bakar; yoksa ve SH17_DIR mevcutsa
    SH17'den gerçek Baret, Yelek ve Maske örnekleri çekip demo_images/ içine kaydeder.
    """
    samples = {}
    tasks = ["helmet", "vest", "mask"]

    for t in tasks:
        cached_path = DEMO_DIR / f"sample_{t}_positive.png"
        if cached_path.exists():
            img = cv2.imread(str(cached_path))
            if img is not None:
                samples[t] = img
                continue

    if len(samples) < 3 and (SH17_DIR / "train_files.txt").exists():
        loader = SH17DataLoader(SH17_DIR)
        for t in tasks:
            if t in samples:
                continue
            X_patches, y_labels = loader.extract_binary_task_patches("val_files.txt", task=t)
            pos_indices = np.where(y_labels == 1)[0]
            # HSV maskesinde belirgin kontur veren gerçek bir pozitif örnek seç
            best_patch = None
            best_area = -1.0
            for idx in pos_indices[:60]:
                feats = extract_hsv_contour_features(X_patches[idx])
                if feats[0] > best_area:
                    best_area = feats[0]
                    best_patch = X_patches[idx]
            if best_patch is not None:
                samples[t] = best_patch
                cv2.imwrite(str(DEMO_DIR / f"sample_{t}_positive.png"), best_patch)

    return samples


def plot_6_real_pipeline_steps():
    """
    Gerçek Baret, Yelek ve Maske görüntüleri üzerinde 6 adımlı görüntü işleme hattını
    ve çıkarılan geometrik ölçümleri (Alan, Dairesellik, Solidity) görselleştirir.
    """
    samples = _get_real_or_cached_samples()
    if not samples:
        print("Uyarı: Gerçek örnek bulunamadı.")
        return

    row_titles = {
        "helmet": "GÖREV 1: BARET (Helmet)",
        "vest": "GÖREV 2: YELEK (Safety Vest)",
        "mask": "GÖREV 3: MASKE (Face Mask)"
    }

    fig, axes = plt.subplots(len(samples), 6, figsize=(18, 3.4 * len(samples)))
    if len(samples) == 1:
        axes = [axes]

    for row_idx, (task_key, patch_bgr) in enumerate(samples.items()):
        orig = cv2.resize(patch_bgr, (64, 64))
        gray = cv2.cvtColor(orig, cv2.COLOR_BGR2GRAY)
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        clahe_img = clahe.apply(gray)

        blurred = cv2.GaussianBlur(orig, (3, 3), 0)
        hsv = cv2.cvtColor(blurred, cv2.COLOR_BGR2HSV)
        mask = create_combined_ppe_mask(hsv)

        # Kontur, Convex Hull ve Ağırlık Merkezi (Centroid) Çizimi
        contour_vis = orig.copy()
        feats = extract_hsv_contour_features(orig)
        area_val, perim_val, ar_val, ext_val, sol_val, circ_val, col_ratio = feats[:7]

        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if contours:
            cnt = max(contours, key=cv2.contourArea)
            hull = cv2.convexHull(cnt)
            cv2.drawContours(contour_vis, [hull], -1, (0, 0, 255), 1)   # Kırmızı: Convex Hull
            cv2.drawContours(contour_vis, [cnt], -1, (0, 255, 0), 2)    # Yeşil: Kontur Sınırı
            M = cv2.moments(cnt)
            if M["m00"] != 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                cv2.circle(contour_vis, (cx, cy), 3, (255, 255, 0), -1)

        hog_vis = _draw_hog_cell_orientations(clahe_img, cell_size=8)

        cols_data = [
            (f"1. Orijinal Kırpım\n({row_titles.get(task_key, task_key)})", cv2.cvtColor(orig, cv2.COLOR_BGR2RGB), None),
            ("2. Gri Tonlama +\nCLAHE Kontrast", clahe_img, "gray"),
            ("3. HSV Uzayı\n(H-S-V Birleşimi)", hsv, None),
            (f"4. HSV Renk Maskesi\n(Oran: %{col_ratio*100:.1f})", mask, "gray"),
            (f"5. Kontur & Hull\nSolidity:{sol_val:.2f} | Circ:{circ_val:.2f}", cv2.cvtColor(contour_vis, cv2.COLOR_BGR2RGB), None),
            ("6. HOG Hücre (8x8)\nGradyan Yönelimleri", cv2.cvtColor(hog_vis, cv2.COLOR_BGR2RGB), None)
        ]

        for col_idx, (col_title, img_arr, cmap_val) in enumerate(cols_data):
            ax = axes[row_idx][col_idx]
            ax.imshow(img_arr, cmap=cmap_val)
            ax.set_title(col_title, fontsize=9.5, weight="bold")
            ax.axis("off")

    fig.suptitle(
        "Uçtan Uca Görüntü İşleme Hattı (Pipeline): Ham Görüntüden HSV Maskeleme, Kontur (Yeşil) / Convex Hull (Kırmızı) ve HOG Gradyanlarına",
        fontsize=13.5, weight="bold", y=1.02
    )
    plt.tight_layout()
    out_path = FIGURES_DIR / "6_goruntu_isleme_hatti_gercek_ornekler.png"
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[6/6] Gerçek örnekli görüntü işleme hattı kaydedildi -> {out_path}")


def run_full_visualization_suite():
    print("\n=== DETAYLI SUNUM VE RAPOR GÖRSELLERİNİN ÜRETİMİ BAŞLADI ===")
    plot_1_algorithm_comparison_dashboard()
    plot_2_augmentation_impact()
    plot_3_grouped_confusion_matrices()
    plot_4_full_feature_correlation_and_distributions()
    plot_5_hazard_analysis_dashboard()
    plot_6_real_pipeline_steps()
    print(f"=== TÜM GRAFİKLER '{FIGURES_DIR}' KLASÖRÜNE KAYDEDİLDİ ===")


if __name__ == "__main__":
    run_full_visualization_suite()