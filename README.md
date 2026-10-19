# TEML — Klasik Görüntü İşleme ve Makine Öğrenmesi ile KKD ve Tehlike Analizi

Bu proje, derin öğrenme (CNN/YOLO) kullanmadan **Klasik Görüntü İşleme (HSV Renk Maskeleme, Morfolojik İşlemler, Kontur Analizi)** ve **Klasik Makine Öğrenmesi (HOG Öznitelik Çıkarımı + SVM, Random Forest, k-NN ve Haar Cascade)** yöntemlerini birleştirerek şantiye ve endüstriyel ortamlarda Kişisel Koruyucu Donanım (Baret, Yelek, Maske) tespiti ve alet kullanımına bağlı potansiyel tehlike analizi gerçekleştirir.

---

## 1. Veri Seti ve Mimari Yaklaşım (SH17 Dataset)

Projede **SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry** (8.099 görsel, 75.994 etiketli nesne kutusu) veri seti kullanılmıştır.
- **Eğitim / Test Ayrımı:** Veri sızıntısını (data leakage) önlemek için veri setinin orijinal `%80 Eğitim (train_files.txt)` ve `%20 Test/Doğrulama (val_files.txt)` ayrımı fotoğraf bazında korunmuştur.
- **Uç Değer (Outlier) Temizliği:** Kontur ve HOG gradyanlarının bozulmaması için Baret ve Yelek görevlerinde `24x24` pikselden küçük, Maske görevinde ise `12x12` pikselden küçük kutular elenmiştir.
- **İkili Sınıflandırma (Binary Classification) Görevleri:**
  1. **Baret (`helmet`):** `helmet` (1 - Pozitif) vs üzerinde baret bulunmayan `head` (0 - Negatif)
  2. **Koruyucu Yelek (`vest`):** `safety-vest` / `safety-suit` (1 - Pozitif) vs yeleksiz `person` üst gövdesi (0 - Negatif)
  3. **Maske / Yüz Koruyucu (`mask`):** `face-mask-medical` / `face-guard` (1 - Pozitif) vs korumasız `face` (0 - Negatif)

---

## 2. Uçtan Uca Görüntü İşleme ve Makine Öğrenmesi Hattı (Pipeline)

1. **Ön İşleme ve Veri Çoğaltma (Data Augmentation):**
   - Kırpılan kutular `64x64` boyuta getirilir, gürültü azaltma için `GaussianBlur(3x3)` ve aydınlatma farklarını dengelemek için gri kanalda `CLAHE (Contrast Limited Adaptive Histogram Equalization)` uygulanır.
   - Sadece eğitim (`%80 Train`) kümesine yatay çevirme (`Flip`) ve `±12°` döndürme uygulanarak veri çoğaltma öncesi ve sonrası başarı farkı ölçülmüştür.
2. **Yöntem 1 & 2 — HSV Renk Maskeleme ve Kontur Analizi (`src/hsv_contour.py`):**
   - RGB uzayı gölge ve ışık şiddetinden doğrudan etkilendiği için görüntü **HSV (Hue, Saturation, Value)** uzayına çevrilir.
   - İş güvenliği ekipmanı renk aralıkları (Sarı, Turuncu, Kırmızı, Mavi, Beyaz) maskelenir ve morfolojik **Açma (`MORPH_OPEN`) + Kapama (`MORPH_CLOSE`)** ile gürültüler temizlenir.
   - En büyük kontur üzerinden 9 sayısal öznitelik çıkarılır: `Area`, `Perimeter`, `AspectRatio`, `Extent`, `Solidity` (Kontur Alanı / Convex Hull Alanı), `Circularity` ($4\pi \times \text{Alan} / \text{Çevre}^2$), `PPE_Color_Ratio`, `Mean_Saturation`, `Mean_Value`.
3. **Yöntem 3 — HOG Öznitelik Çıkarımı ve Sınıflandırma (`src/hog_models.py`):**
   - `8x8` hücre boyutu, `16x16` blok normalizasyonu ve `9` yönlü gradyan histogramı ile **1.764 boyutlu HOG vektörü** çıkarılır ve 9 boyutlu HSV+Kontur vektörüyle birleştirilerek **1.773 boyutlu öznitelik vektörü** elde edilir.
   - `StandardScaler` ile ölçeklenen veriler üzerinde **5-Katlı Çapraz Doğrulama (5-Fold Stratified CV)** ve `GridSearchCV` ile **SVM (Linear/RBF), Random Forest ve k-NN** modelleri eğitilip kıyaslanır.
4. **Yöntem 4 — Haar Cascade Karşılaştırması (`src/haar_detector.py`):**
   - Viola-Jones tabanlı `CascadeClassifier` ile yüz/kafa tespiti ve alt-yüz kapanma analizi yapılarak klasik ML modelleriyle hız (FPS) ve F1-Skoru açısından kıyaslanır.
5. **Alet Kullanımı ve Potansiyel Tehlike Analizi (`src/hazard_analyzer.py`):**
   - İşçinin (`person`) el aleti (`tools`) kullanırken aletin yüze (`Norm_Tool_Face_Dist`) ve çıplak ele (`Norm_Tool_BareHand_Dist`) olan normalize Öklid mesafesi, alet alan oranı (`Tool_Area_Ratio`), HSV parlaklık kanalındaki kıvılcım/ark oranı (`Spark_Brightness_Ratio`, $V > 240$) ve eksik KKD sayısı (`Missing_PPE_Count`) üzerinden potansiyel tehlike skoru hesaplanır.

---

## 3. Elde Edilen Deneysel Sonuçlar (%20 Test Kümesi Özeti)

| Görev | Algoritma | 5-Fold CV Acc (±Std) | Test Accuracy | Precision | Recall | F1-Score | ROC-AUC | Hız (FPS) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baret (Aug Öncesi)** | HOG+HSV + SVM (RBF, C=10) | %89.67 (±0.0096) | %90.70 | %90.26 | %91.23 | %90.74 | 0.9691 | ~950 |
| **Baret (Aug Sonrası)** | **HOG+HSV + SVM (RBF, C=10)** | **%93.60 (±0.0085)** | **%91.50** | **%91.10** | **%91.98** | **%91.54** | **0.9765** | ~320 |
| **Baret (Aug Sonrası)** | HOG+HSV + Random Forest | %88.01 (±0.0052) | %83.74 | %82.83 | %85.13 | %83.97 | 0.9250 | ~1950 |
| **Baret (Aug Sonrası)** | HOG+HSV + k-NN (k=5) | %77.01 (±0.0055) | %72.89 | %94.58 | %48.56 | %64.17 | 0.8773 | 1414.0 |
| **Yelek (Aug Sonrası)** | **HOG+HSV + SVM (RBF, C=10)** | **%93.03 (±0.0090)** | **%88.59** | **%97.05** | **%87.67** | **%92.12** | **0.9545** | 311.9 |
| **Maske (Aug Sonrası)** | **HOG+HSV + SVM (RBF, C=10)** | **%93.63 (±0.0150)** | **%92.41** | **%92.93** | **%97.71** | **%95.26** | **0.9882** | 687.9 |
| **Maske (Baz Model)** | Haar Cascade (Baseline) | %50.43 (±0.0525) | %50.45 | %78.57 | %50.29 | %61.32 | 0.5227 | 313.3 |

---

## 4. Ekip Arkadaşları İçin Kurulum ve Çalıştırma Rehberi

### A. 13.1 GB Veri Setini İNDİRMEDEN Çalıştırma (Önerilen Hızlı Yöntem)
Eğitilmiş model ağırlıkları (`models/*.joblib`), çıkarılmış öznitelik tabloları (`data/processed/*.csv`) ve sonuç metrikleri (`results/*.csv`) repoda hazır bulunmaktadır. **13.1 GB veri setini indirmenize gerek yoktur.**

1. Repoyu klonlayın ve gerekli paketleri kurun:
   ```bash
   git clone [https://github.com/Nyxa48/TEML.git](https://github.com/Nyxa48/TEML.git)
   cd TEML
   python -m pip install -r requirements.txt

2. Sunum grafiklerini ve görsel kanıt panolarını (results/figures/*.png) yeniden üretmek için:
   ```bash
   python src/visualizer.py

3. Herhangi bir fotoğrafı hazır eğitilmiş modellerle analiz etmek için:
   ```bash
   python main_pipeline.py --mode predict --image demo_images/sample_helmet_positive.png

### B. Sıfırdan Eğitim Yapmak İsteyenler İçin (13.1 GB SH17 Veri Seti İle)
Modelleri baştan eğitmek isterseniz:

Kaggle üzerinden SH17 Dataset for PPE Detection veri setini indirin.

Dosyaları data/raw/sh17/ klasörüne (images/, labels/, train_files.txt, val_files.txt içeride olacak şekilde) çıkartın.

Eğitimi başlatın:

Bash
python main_pipeline.py --mode train
python src/visualizer.py
5. Klasör ve Dosya Yapısı
Plaintext
TEML/
├── configs/params.py          # HSV renk sınırları, HOG ve SVM hiperparametre ayarları
├── src/
│   ├── data_loader.py         # SH17 YOLO/VOC etiket okuyucu ve %80/%20 ayrım modülü
│   ├── hsv_contour.py         # HSV renk maskeleme, morfoloji ve kontur öznitelik çıkarımı
│   ├── hog_models.py          # HOG + HSV birleştirici, SVM/RF/k-NN eğitimi ve .joblib kaydı
│   ├── haar_detector.py       # Haar Cascade yüz/bölge tespiti ve performans analizi
│   ├── hazard_analyzer.py     # El aleti (tools) ve eksik KKD bazlı potansiyel tehlike analizi
│   └── visualizer.py          # Sunum için 6 detaylı grafik ve görsel kanıt üretici
├── models/                    # Eğitilmiş hazır modeller (.joblib)
├── data/processed/            # Çıkarılmış sayısal öznitelik tabloları (.csv)
├── results/                   # Model karşılaştırma metrikleri (.csv) ve figures/ (.png)
├── demo_images/               # Veri seti olmadan test yapmak için örnek görseller
└── main_pipeline.py           # Eğitim (--mode train) ve Tekil Tahmin (--mode predict) komuta merkezi

---

### 3. Çalıştırma ve GitHub'a Gönderme Komutları

Dosyaları kaydettikten sonra terminalde sırasıyla şu komutları çalıştırarak yeni grafikleri üret ve GitHub'a gönder:

```cmd
python src/visualizer.py
git add src/visualizer.py README.md
git add -f results/figures/*.png demo_images/*.png
git commit -m "feat: detayli sunum grafikleri, gercek SH17 pipeline gorseli ve ekip README rehberi eklendi"
git push origin main