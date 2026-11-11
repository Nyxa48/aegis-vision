import argparse
from pathlib import Path
import cv2
import pandas as pd

from configs.params import SH17_DIR, PROCESSED_DIR, RESULTS_DIR
from src.data_loader import SH17DataLoader
from src.hsv_contour import build_hsv_contour_dataframe
from src.hog_models import (
    augment_training_patches,
    train_and_evaluate_models,
    predict_single_patch
)
from src.haar_detector import HaarCascadeAnalyzer
from src.hazard_analyzer import build_sh17_hazard_dataset


def run_training_pipeline():
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    loader = SH17DataLoader(SH17_DIR)
    haar = HaarCascadeAnalyzer()

    all_metrics = []

    for task in ["helmet", "vest", "mask"]:
        print(f"\n==========================================")
        print(f"GÖREV BAŞLIYOR: {task.upper()} (%80 Train / %20 Val-Test)")
        print(f"==========================================")

        X_train, y_train = loader.extract_binary_task_patches("train_files.txt", task=task)
        X_test, y_test = loader.extract_binary_task_patches("val_files.txt", task=task)

        print(f"Eğitim Örnek Sayısı: {len(X_train)} | Test Örnek Sayısı: {len(X_test)}")
        print(f"Elenen Küçük Kutu Sayısı: {loader.discarded_small_boxes}")

        # 1. HSV ve Kontur Öznitelik İstatistikleri (Ortalama, Std, Korelasyon)
        df_hsv = build_hsv_contour_dataframe(X_train, y_train)
        df_hsv.to_csv(PROCESSED_DIR / f"{task}_hsv_contour_features.csv", index=False)

        stats_df = df_hsv.describe().T[["mean", "std", "min", "max"]].round(4)
        stats_df.to_csv(RESULTS_DIR / f"{task}_feature_stats.csv")
        print(f"\n--- {task.upper()} HSV & Kontur Öznitelik İstatistikleri ---")
        print(stats_df)

        corr_series = df_hsv.corr()["Target"].sort_values(ascending=False).round(4)
        corr_series.to_csv(RESULTS_DIR / f"{task}_feature_correlations.csv")
        print(f"\n--- {task.upper()} Hedef (Target) Korelasyonları ---")
        print(corr_series)

        # 2. Veri Çoğaltma (Augmentation) Öncesi Eğitim ve Kıyaslama
        print(f"\n--- {task.upper()} Veri Çoğaltma ÖNCESİ Model Kıyaslaması ---")
        df_no_aug = train_and_evaluate_models(X_train, y_train, X_test, y_test, task_name=f"{task}_no_aug")
        all_metrics.append(df_no_aug)

        # 3. Veri Çoğaltma (Augmentation) Sonrası Eğitim ve Kıyaslama
        print(f"\n--- {task.upper()} Veri Çoğaltma SONRASI Model Kıyaslaması ---")
        aug_res = augment_training_patches(X_train, y_train)
        if isinstance(aug_res, tuple) and len(aug_res) == 3:
            X_train_aug, y_train_aug, groups = aug_res
            try:
                df_aug = train_and_evaluate_models(X_train_aug, y_train_aug, X_test, y_test, task_name=task, groups=groups)
            except TypeError:
                df_aug = train_and_evaluate_models(X_train_aug, y_train_aug, X_test, y_test, task_name=task)
        else:
            X_train_aug, y_train_aug = aug_res
            df_aug = train_and_evaluate_models(X_train_aug, y_train_aug, X_test, y_test, task_name=task)
        all_metrics.append(df_aug)

        # 4. Haar Cascade Karşılaştırması
        if task == "mask":
            haar_res = haar.evaluate_haar_on_patches(X_test, y_test)
            all_metrics.append(pd.DataFrame([haar_res]))

    final_metrics_df = pd.concat(all_metrics, ignore_index=True)
    final_metrics_df.to_csv(RESULTS_DIR / "model_comparison_metrics.csv", index=False)
    print("\n=== TÜM ALGORİTMALARIN KARŞILAŞTIRMA TABLOSU ===")
    print(final_metrics_df.to_string(index=False))

    # 5. Alet Kullanımı ve Potansiyel Tehlike Analizi
    print("\n=== ALET KULLANIMI VE POTANSİYEL TEHLİKE ANALİZİ ÇIKARILIYOR ===")
    df_hazard = build_sh17_hazard_dataset(loader, split_file="train_files.txt", max_images=600)
    df_hazard.to_csv(PROCESSED_DIR / "tool_hazard_features.csv", index=False)

    if not df_hazard.empty:
        hazard_corr = df_hazard.corr()["Potential_Hazard_Label"].sort_values(ascending=False).round(4)
        hazard_corr.to_csv(RESULTS_DIR / "hazard_correlations.csv")
        print("\n--- Potansiyel Tehlike Korelasyon Analizi ---")
        print(hazard_corr)


def run_single_image_inference(image_path: str):
    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Görsel okunamadı: {image_path}")

    haar = HaarCascadeAnalyzer()
    rois = haar.extract_candidate_rois_from_raw_image(img)
    output = img.copy()

    for roi in rois:
        hx1, hy1, hx2, hy2 = roi["head_helmet_box"]
        fx1, fy1, fx2, fy2 = roi["face_box"]
        vx1, vy1, vx2, vy2 = roi["torso_vest_box"]

        head_crop = img[hy1:hy2, hx1:hx2]
        face_crop = img[fy1:fy2, fx1:fx2]
        vest_crop = img[vy1:vy2, vx1:vx2]

        if head_crop.size > 0:
            h_pred, h_prob = predict_single_patch(head_crop, task_name="helmet")
            h_color = (0, 255, 0) if h_pred == 1 else (0, 0, 255)
            h_label = f"Baret: {'VAR' if h_pred == 1 else 'YOK'} ({h_prob:.2f})"
            cv2.rectangle(output, (hx1, hy1), (hx2, hy2), h_color, 2)
            cv2.putText(output, h_label, (hx1, max(20, hy1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, h_color, 2)

        if face_crop.size > 0:
            m_pred, m_prob = predict_single_patch(face_crop, task_name="mask")
            m_color = (0, 255, 0) if m_pred == 1 else (0, 165, 255)
            m_label = f"Maske: {'VAR' if m_pred == 1 else 'YOK'} ({m_prob:.2f})"
            cv2.rectangle(output, (fx1, fy1), (fx2, fy2), m_color, 2)
            cv2.putText(output, m_label, (fx1, min(img.shape[0] - 10, fy2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, m_color, 2)

        if vest_crop.size > 0:
            v_pred, v_prob = predict_single_patch(vest_crop, task_name="vest")
            v_color = (0, 255, 0) if v_pred == 1 else (0, 0, 255)
            v_label = f"Yelek: {'VAR' if v_pred == 1 else 'YOK'} ({v_prob:.2f})"
            cv2.rectangle(output, (vx1, vy1), (vx2, vy2), v_color, 2)
            cv2.putText(output, v_label, (vx1, min(img.shape[0] - 10, vy2 + 20)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, v_color, 2)

    out_path = RESULTS_DIR / f"analyzed_{Path(image_path).name}"
    cv2.imwrite(str(out_path), output)
    print(f"Analiz tamamlandı. Sonuç görseli kaydedildi: {out_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="TEML - KKD ve Potansiyel Tehlike Analiz Hattı")
    parser.add_argument("--mode", choices=["train", "predict"], default="train", help="Çalışma modu: train veya predict")
    parser.add_argument("--image", type=str, default="", help="Predict modu için görsel yolu")
    args = parser.parse_args()

    if args.mode == "train":
        run_training_pipeline()
    else:
        if not args.image:
            print("Hata: '--mode predict' kullanırken '--image dosya_yolu.jpg' belirtmelisiniz.")
        else:
            run_single_image_inference(args.image)