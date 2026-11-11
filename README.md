# Aegis-Vision

[ English ](#english) &nbsp;&middot;&nbsp; [ Türkçe ](#turkce)

---

<h2 id="english">English</h2>

**Aegis-Vision** is an interpretable, end-to-end **Classical Computer Vision** and **Machine Learning** pipeline for industrial Personal Protective Equipment (PPE) compliance and occupational hazard analysis—built without deep learning (CNN/YOLO) dependencies.

### 1. Dataset & Leakage-Free Validation (SH17)

Built on **SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry** (8,099 images, 75,994 annotated bounding boxes):

- **Strict Train/Val Split**: Preserves the original 80% Train / 20% Validation image-level partition (`StratifiedGroupKFold(n_splits=5)`) so augmented crops from the same source image never leak across folds.
- **3 Anatomical Protection Tasks**:
  1. **Head & Hearing Protection (`helmet`)**: `helmet` / `ear-mufs` (Positive) vs unprotected `head` (Negative)
  2. **Torso Protection (`vest`)**: `safety-vest` / `safety-suit` / `medical-suit` (Positive) vs unprotected upper torso (Negative)
  3. **Facial & Respiratory Protection (`mask`)**: `face-mask-medical` / `face-guard` / `glasses` (Positive) vs unprotected `face` (Negative)
- **Uncertainty Gate (`UNCERTAIN / -1`)**: Avoids false alarms on occluded, back-facing, or backlit silhouettes (`HSV Value < 0.14` or borderline SVM probability `38%–62%`).

### 2. Feature Engineering & Model Benchmarks

Each $64 \times 64$ ROI undergoes `GaussianBlur(3x3)` and grayscale `CLAHE` illumination normalization before extracting a fused **1,807-dimensional feature vector**:
- **1,764-D HOG descriptor** ($8 \times 8$ cells, $16 \times 16$ block normalization, 9 orientation bins)
- **9-D HSV & Morphological Contour descriptor** (`MORPH_OPEN` + `MORPH_CLOSE`, `Area`, `Perimeter`, `AspectRatio`, `Extent`, `Solidity`, `Circularity`, `PPE_Color_Ratio`, `Mean_Saturation`, `Mean_Value`)
- **34-D Normalized HSV Color Histogram** (`H: 18`, `S: 8`, `V: 8` bins)

| Task | RBF SVM ($C=5.0$) Test Accuracy | RBF SVM F1-Score | k-NN ($k=5$) F1-Score |
| :--- | :---: | :---: | :---: |
| **Head Protection (`helmet`)** | **93.51%** | **93.38%** | 89.73% |
| **Torso Protection (`vest`)** | **90.43%** | **90.32%** | 77.84% |
| **Facial Protection (`mask`)** | **96.29%** | **96.32%** | 80.00% |

### 3. Spatial Hazard Scoring (`src/hazard_analyzer.py`)

Computes real-time occupational hazard scores during active tool usage (`tools`) based on normalized Euclidean distances from tool to face (`< 0.34`) and bare hands (`< 0.26`), tool-to-person area ratio, arc/spark pixel ratio (`> 0.015`), and missing PPE count.

### Quick Start (Without Downloading the 13.1 GB Dataset)

Pre-trained model bundles (`models/*.joblib`), extracted feature tables (`data/processed/*.csv`), and evaluation metrics (`results/*.csv`) are included in the repository:

```bash
git clone https://github.com/Nyxa48/aegis-vision.git
cd aegis-vision
python -m pip install -r requirements.txt

# Launch interactive analysis showcase
python demo_showcase.py

# Analyze a custom image
python demo_showcase.py --image path/to/image.jpg

# Run unit test suite
python -m unittest discover -s tests -v
```

---

<h2 id="turkce">Türkçe</h2>

**Aegis-Vision**, derin öğrenme (CNN/YOLO) kullanmadan **Klasik Görüntü İşleme (HSV Renk Maskeleme, Morfolojik İşlemler, Kontur Analizi)** ve **Klasik Makine Öğrenmesi (HOG Öznitelik Çıkarımı + SVM, Random Forest, k-NN ve Haar Cascade)** yöntemlerini birleştirerek endüstriyel ortamlarda Kişisel Koruyucu Donanım (Baret, Yelek, Maske) tespiti ve alet kullanımına bağlı potansiyel tehlike analizi gerçekleştirir.

### 1. Veri Seti ve Mimari Yaklaşım (SH17 Dataset)

Projede **SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry** (8.099 görsel, 75.994 etiketli nesne kutusu) veri seti kullanılmıştır.

- **Eğitim / Test Ayrımı:** Veri sızıntısını (data leakage) önlemek için veri setinin orijinal `%80 Eğitim` ve `%20 Test/Doğrulama` ayrımı fotoğraf bazında korunmuş ve `StratifiedGroupKFold(n_splits=5)` ile değerlendirilmiştir.
- **3 Anatomik Koruma Bölgesi:**
  1. **Baş ve İşitme Koruması (`helmet`):** `helmet`, `ear-mufs` (1 - Pozitif) vs korumasız `head` (0 - Negatif)
  2. **Gövde Koruması (`vest`):** `safety-vest`, `safety-suit`, `medical-suit` (1 - Pozitif) vs korumasız üst gövde (0 - Negatif)
  3. **Yüz, Göz ve Solunum Koruması (`mask`):** `face-mask-medical`, `face-guard`, `glasses` (1 - Pozitif) vs korumasız `face` (0 - Negatif)
- **`BELİRSİZ (-1)` Karar Durumu:** Çalışanın sırtı dönükse, görüntü ters ışıkta silüet halindeyse (`HSV Value < 0.14`) veya SVM olasılık skoru sınır bölgesindeyse (`%38 - %62`), yanlış alarm üretmek yerine bölgeyi `BELİRSİZ` olarak işaretler.

### 2. Öznitelik Mühendisliği (1.807 Boyutlu Vektör) ve Model Sonuçları

`64x64` boyuta getirilen bölgelere `GaussianBlur(3x3)` ve `CLAHE` aydınlatma dengelemesi uygulandıktan sonra **1.764 boyutlu HOG vektörü**, **9 boyutlu HSV+Morfolojik Kontur vektörü** ve **34 boyutlu HSV renk histogramı** birleştirilerek **1.807 boyutlu öznitelik vektörü** elde edilir:

- **Baret (`helmet`):** RBF SVM Test Doğruluğu **%93.51**, F1 **%93.38** (k-NN F1: %89.73)
- **Yelek (`vest`):** RBF SVM Test Doğruluğu **%90.43**, F1 **%90.32** (k-NN F1: %77.84)
- **Maske (`mask`):** RBF SVM Test Doğruluğu **%96.29**, F1 **%96.32** (k-NN F1: %80.00)
- **Haar Cascade (`mask_vs_face_haar`):** Test Doğruluğu **%58.86**, F1 **%56.10**

### 3. Kurulum ve Çalıştırma (13.1 GB Veri Setini İndirmeden)

Eğitilmiş modeller (`models/*.joblib`) ve işlenmiş öznitelik tabloları (`data/processed/*.csv`) repoda hazır bulunmaktadır:

```bash
git clone https://github.com/Nyxa48/aegis-vision.git
cd aegis-vision
python -m pip install -r requirements.txt

# Canlı analiz ekranını başlat
python demo_showcase.py

# Tekil fotoğraf analiz et
python demo_showcase.py --image dosya_yolu.jpg

# Birim testleri çalıştır
python -m unittest discover -s tests -v
```

### 4. Klasör ve Dosya Yapısı

- `configs/params.py` : HSV renk sınırları, HOG ve SVM hiperparametre ayarları
- `src/data_loader.py` : SH17 XML/YOLO etiket okuyucu ve %80/%20 ayrım modülü
- `src/hsv_contour.py` : HSV renk maskeleme, morfoloji ve kontur öznitelik çıkarımı
- `src/hog_models.py` : 1.807-D HOG + HSV birleştirici, önbellekli SVM/RF/k-NN eğitimi
- `src/haar_detector.py` : Haar Cascade yüz/bölge tespiti ve performans analizi
- `src/hazard_analyzer.py` : El aleti (`tools`), ark/kıvılcım ve eksik KKD bazlı tehlike analizi
- `src/visualizer.py` : Değerlendirme grafikleri ve görsel kanıt üretici
- `demo_showcase.py` : İnteraktif canlı analiz kontrol paneli
- `main_pipeline.py` : Eğitim (`--mode train`) ve tahmin (`--mode predict`) komuta merkezi
- `tests/test_teml_pipeline.py` : Uçtan uca birim test paketi
