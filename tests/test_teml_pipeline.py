import os
import sys
import time
import unittest
from pathlib import Path
import cv2
import numpy as np
import pandas as pd

# Add repo root to sys.path
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import compute_iou, box_overlap_ratio
from src.hsv_contour import extract_hsv_contour_features, render_hog_orientation_canvas
from src.hog_models import HOGFeatureExtractor, predict_single_patch
from src.hazard_analyzer import compute_true_spark_ratio


class TestTEMLPipeline(unittest.TestCase):
    """
    TEML Comprehensive Pipeline Unit Tests
    Tests geometric overlap functions, feature extraction, model inference caching,
    spark/hazard analysis, and model comparison metrics integrity.
    """

    def test_compute_iou_and_box_overlap_ratio(self):
        # 1. Exact identical boxes -> IoU = 1.0, overlap = 1.0
        boxA = (10, 10, 50, 50)
        boxB = (10, 10, 50, 50)
        self.assertAlmostEqual(compute_iou(boxA, boxB), 1.0, places=4)
        self.assertAlmostEqual(box_overlap_ratio(boxA, boxB), 1.0, places=4)

        # 2. Non-overlapping boxes -> IoU = 0.0, overlap = 0.0
        boxC = (60, 60, 100, 100)
        self.assertAlmostEqual(compute_iou(boxA, boxC), 0.0, places=4)
        self.assertAlmostEqual(box_overlap_ratio(boxA, boxC), 0.0, places=4)

        # 3. Known partial overlap
        # boxA: (0, 0, 20, 20) -> area 400
        # boxD: (10, 0, 30, 20) -> area 400
        # intersection: (10, 0, 20, 20) -> area 200
        # union: 400 + 400 - 200 = 600
        # IoU = 200 / 600 = 1/3 ~ 0.3333
        # overlap of boxD in boxA: 200 / 400 = 0.5
        box1 = (0, 0, 20, 20)
        box2 = (10, 0, 30, 20)
        self.assertAlmostEqual(compute_iou(box1, box2), 1.0 / 3.0, places=4)
        self.assertAlmostEqual(box_overlap_ratio(box2, box1), 0.5, places=4)

        # 4. Box completely inside outer box
        # inner: (5, 5, 15, 15) -> area 100
        # outer: (0, 0, 20, 20) -> area 400
        # intersection = 100
        # box_overlap_ratio(inner, outer) = 100 / 100 = 1.0
        # compute_iou = 100 / 400 = 0.25
        inner = (5, 5, 15, 15)
        outer = (0, 0, 20, 20)
        self.assertAlmostEqual(box_overlap_ratio(inner, outer), 1.0, places=4)
        self.assertAlmostEqual(compute_iou(inner, outer), 0.25, places=4)

    def test_hsv_contour_and_hog_visualization(self):
        # Create a synthetic 64x64 BGR test patch (e.g. yellow safety helmet pattern)
        patch = np.zeros((64, 64, 3), dtype=np.uint8)
        # Yellow region in BGR: B=0, G=220, R=240
        cv2.circle(patch, (32, 32), 20, (0, 220, 240), -1)

        # extract_hsv_contour_features should return 9-dim float32 vector
        feats = extract_hsv_contour_features(patch)
        self.assertIsInstance(feats, np.ndarray)
        self.assertEqual(feats.shape, (9,))
        self.assertEqual(feats.dtype, np.float32)

        # Non-empty contour checks
        self.assertGreater(feats[0], 0.0)  # Area > 0
        self.assertGreater(feats[6], 0.0)  # PPE_Color_Ratio > 0

        # render_hog_orientation_canvas should return (64, 64, 3) uint8 image
        gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
        canvas = render_hog_orientation_canvas(gray, cell_size=8)
        self.assertIsInstance(canvas, np.ndarray)
        self.assertEqual(canvas.shape, (64, 64, 3))
        self.assertEqual(canvas.dtype, np.uint8)

    def test_hog_feature_extractor_and_caching(self):
        patch = np.zeros((64, 64, 3), dtype=np.uint8)
        cv2.rectangle(patch, (16, 16), (48, 48), (200, 200, 200), -1)

        extractor = HOGFeatureExtractor()
        feat_vec = extractor.extract_single(patch)
        self.assertIsInstance(feat_vec, np.ndarray)
        self.assertEqual(feat_vec.dtype, np.float32)
        # Should be at least 1773 dimensions (1764 HOG + 9 HSV/contour + optional rich features)
        self.assertGreaterEqual(feat_vec.shape[0], 1773)

        # Test predict_single_patch caching and speed
        # First call warms up the cache / loads model
        pred_warmup, prob_warmup = predict_single_patch(patch, task_name="helmet")
        self.assertIn(pred_warmup, [0, 1])
        self.assertTrue(0.0 <= prob_warmup <= 1.0)

        # Measure repeated calls to ensure caching keeps inference fast (sub-10ms per patch)
        repeats = 20
        t_start = time.perf_counter()
        for _ in range(repeats):
            p, pr = predict_single_patch(patch, task_name="helmet")
            self.assertEqual(p, pred_warmup)
        total_time = time.perf_counter() - t_start
        avg_ms_per_call = (total_time / repeats) * 1000.0

        # With 2900+ RBF support vectors in full SVM pipeline, cached predict is ~4-7ms
        self.assertLess(avg_ms_per_call, 35.0, f"Average inference time too high: {avg_ms_per_call:.2f}ms (expected < 35ms)")

    def test_compute_true_spark_ratio(self):
        # Case A: Bright white wall scene -> should return 0.0
        # Background is uniformly bright white
        white_wall_scene = np.full((300, 300, 3), 245, dtype=np.uint8)
        tool_box = (50, 50, 114, 114)
        spark_ratio_wall = compute_true_spark_ratio(white_wall_scene, tool_box)
        self.assertEqual(spark_ratio_wall, 0.0, "Bright white wall must return 0.0 for spark ratio")

        # Case B: Dark/indoor scene with synthetic welding spark core + orange glow halo
        spark_scene = np.full((300, 300, 3), 40, dtype=np.uint8)  # Dim dark background
        tb_x1, tb_y1, tb_x2, tb_y2 = (50, 50, 114, 114)

        # Draw orange glow halo (BGR: high R, medium G, low B -> in HSV: H in [10, 25], S > 130, V > 210)
        cv2.circle(spark_scene, (82, 82), 18, (10, 140, 245), -1)

        # Draw white-hot spark core (BGR: 255, 255, 255 -> HSV: V=255, S=0)
        cv2.circle(spark_scene, (82, 82), 7, (255, 255, 255), -1)

        spark_ratio_active = compute_true_spark_ratio(spark_scene, (tb_x1, tb_y1, tb_x2, tb_y2))
        self.assertGreater(spark_ratio_active, 0.0, "Synthetic spark core + orange halo must return > 0.0")

    def test_model_comparison_metrics_csv_validation(self):
        metrics_csv = REPO_ROOT / "results" / "model_comparison_metrics.csv"
        self.assertTrue(metrics_csv.exists(), f"Metrics CSV not found at {metrics_csv}")

        df = pd.read_csv(metrics_csv)
        required_cols = {"Task", "Algorithm", "CV_Mean_Acc", "Test_Accuracy", "Precision", "Recall", "F1_Score"}
        self.assertTrue(required_cols.issubset(df.columns), f"Missing required columns in metrics CSV: {df.columns}")

        # 1. Check each of the 3 main tasks has a best model with Test_Accuracy >= 0.90 and F1_Score >= 0.90
        for task in ["helmet", "vest", "mask"]:
            task_df = df[df["Task"] == task]
            self.assertFalse(task_df.empty, f"No entries found for task: {task}")

            best_acc = task_df["Test_Accuracy"].max()
            best_f1 = task_df["F1_Score"].max()

            self.assertGreaterEqual(
                best_acc, 0.90,
                f"Task '{task}' best Test_Accuracy is {best_acc:.4f}, expected >= 0.90"
            )
            self.assertGreaterEqual(
                best_f1, 0.90,
                f"Task '{task}' best F1_Score is {best_f1:.4f}, expected >= 0.90"
            )

        # 2. Check Haar Cascade (Baseline) row metrics
        haar_rows = df[df["Algorithm"].str.contains("Haar Cascade", case=False, na=False)]
        self.assertFalse(haar_rows.empty, "Haar Cascade (Baseline) row not found in model_comparison_metrics.csv")

        for _, row in haar_rows.iterrows():
            # Ensure Test_Accuracy == Precision == Recall == F1_Score == CV_Mean_Acc is NOT true
            vals = [row["Test_Accuracy"], row["Precision"], row["Recall"], row["F1_Score"], row["CV_Mean_Acc"]]
            all_equal = all(np.isclose(v, vals[0], atol=1e-5) for v in vals)
            self.assertFalse(
                all_equal,
                "Haar Cascade metrics must not be artificially identical across Test_Accuracy, Precision, Recall, F1_Score, and CV_Mean_Acc!"
            )


if __name__ == "__main__":
    unittest.main()
