# TEML — Klasik Görüntü İşleme ve Makine Öğrenmesi ile KKD ve Tehlike Analizi

Bu proje, derin öğrenme (CNN/YOLO) kullanmadan **Klasik Görüntü İşleme (HSV Renk Maskeleme, Morfolojik İşlemler, Kontur Analizi)** ve **Klasik Makine Öğrenmesi (HOG Öznitelik Çıkarımı + SVM, Random Forest, k-NN ve Haar Cascade)** yöntemlerini birleştirerek şantiye ve endüstriyel ortamlarda Kişisel Koruyucu Donanım (Baret, Yelek, Maske) tespiti ve alet kullanımına bağlı potansiyel tehlike analizi gerçekleştirir.

---

## 1. Veri Seti ve Mimari Yaklaşım (SH17 Dataset)

Projede **SH17: A Dataset for Human Safety and Personal Protective Equipment Detection in Manufacturing Industry** (8.099 görsel, 75.994 etiketli nesne kutusu) veri seti kullanılmıştır.

* **Eğitim / Test Ayrımı:** Veri sızıntısını (data leakage) önlemek için veri setinin orijinal `%80 Eğitim (train_files.txt)` ve `%20 Test/Doğrulama (val_files.txt)` ayrımı fotoğraf bazında korunmuştur.
* **Etiket Doğrulaması:** Sınıf kaymalarını önlemek için Pascal VOC (`voc_labels/*.xml`) metin etiketleri önceliklendirilmiş ve YOLO (`labels/*.txt`) sınıf ID eşleşmeleri otomatik doğrulanmıştır.
* **Uç Değer (Outlier) Temizliği:** Kontur ve HOG gradyanlarının bozulmaması için Baret ve Yelek görevlerinde `24x24` pikselden küçük, Maske görevinde ise `12x12` pikselden küçük kutular elenmiştir.
* **İkili Sınıflandırma (Binary Classification) Görevleri:**
  1. **Baret (`helmet`):** `helmet` (1 - Pozitif) vs üzerinde baret bulunmayan `head` (0 - Negatif)
  2. **Koruyucu Yelek (`vest`):** `safety-vest` (1 - Pozitif) vs yeleksiz `person` üst gövdesi (0 - Negatif)
  3. **Maske / Yüz Koruyucu (`mask`):** `face-mask-medical` / `face-guard` (1 - Pozitif) vs korumasız `face` (0 - Negatif)

---

## 2. Uçtan Uca Görüntü İşleme ve Makine Öğrenmesi Hattı (Pipeline)

1. **Ön İşleme ve Veri Çoğaltma (Data Augmentation):**
   * Kırpılan kutular `64x64` boyuta getirilir, gürültü azaltma için `GaussianBlur(3x3)` ve aydınlatma farklarını dengelemek için gri kanalda `CLAHE` uygulanır.
   * Sadece eğitim (`%80 Train`) kümesine yatay çevirme (`Flip`) ve `±12°` döndürme uygulanarak veri çoğaltma öncesi ve sonrası başarı farkı ölçülmüştür.
2. **Yöntem 1 ve 2 — HSV Renk Maskeleme ve Kontur Analizi (`src/hsv_contour.py`):**
   * RGB uzayı gölge ve ışık şiddetinden doğrudan etkilendiği için görüntü **HSV (Hue, Saturation, Value)** uzayına çevrilir.
   * İş güvenliği ekipmanı renk aralıkları (Sarı, Turuncu, Kırmızı, Mavi, Beyaz) maskelenir ve morfolojik **Açma (`MORPH_OPEN`) + Kapama (`MORPH_CLOSE`)** ile gürültüler temizlenir.
   * En büyük kontur üzerinden 9 sayısal öznitelik çıkarılır: `Area`, `Perimeter`, `AspectRatio`, `Extent`, `Solidity`, `Circularity`, `PPE_Color_Ratio`, `Mean_Saturation`, `Mean_Value`.
3. **Yöntem 3 — HOG Öznitelik Çıkarımı ve Sınıflandırma (`src/hog_models.py`):**
   * `8x8` hücre boyutu, `16x16` blok normalizasyonu ve `9` yönlü gradyan histogramı ile **1.764 boyutlu HOG vektörü** çıkarılır ve 9 boyutlu HSV+Kontur vektörüyle birleştirilerek **1.773 boyutlu öznitelik vektörü** elde edilir.
   * `StandardScaler` ile ölçeklenen veriler üzerinde **5-Katlı Çapraz Doğrulama (5-Fold Stratified CV)** ve `GridSearchCV` ile **SVM (Linear/RBF), Random Forest ve k-NN** modelleri eğitilip kıyaslanır.
4. **Yöntem 4 — Haar Cascade Karşılaştırması (`src/haar_detector.py`):**
   * Viola-Jones tabanlı `CascadeClassifier` ile yüz/kafa tespiti ve alt-yüz kapanma analizi yapılarak klasik ML modelleriyle hız (FPS) ve F1-Skoru açısından kıyaslanır.
5. **Alet Kullanımı ve Potansiyel Tehlike Analizi (`src/hazard_analyzer.py`):**
   * İşçinin (`person`) el aleti (`tools`) kullanırken aletin yüze (`Norm_Tool_Face_Dist`) ve çıplak ele (`Norm_Tool_BareHand_Dist`) olan normalize Öklid mesafesi, alet alan oranı (`Tool_Area_Ratio`), HSV parlaklık kanalındaki kıvılcım/ark oranı (`Spark_Brightness_Ratio`, V > 240) ve eksik KKD sayısı (`Missing_PPE_Count`) üzerinden potansiyel tehlike skoru hesaplanır.

---

## 3. Ekip Arkadaşları İçin Kurulum ve Çalıştırma Rehberi

### A. 13.1 GB Veri Setini İndirmeden Çalıştırma (Önerilen Hızlı Yöntem)

Eğitilmiş model ağırlıkları (`models/*.joblib`), çıkarılmış öznitelik tabloları (`data/processed/*.csv`), örnek sahneler (`demo_images/`) ve sonuç metrikleri (`results/*.csv`) repoda hazır bulunmaktadır. **13.1 GB veri setini indirmenize gerek yoktur.**

1. Repoyu klonlayın ve gerekli paketleri kurun:

   git clone [https://github.com/Nyxa48/TEML.git](https://github.com/Nyxa48/TEML.git)
   cd TEML
   python -m pip install -r requirements.txt

2. Canlı jüri sunum ve analiz ekranını başlatmak için:

   python demo_showcase.py

3. Sunum grafiklerini ve görsel kanıt panolarını (`results/figures/*.png`) yeniden üretmek için:

   python src/visualizer.py

4. Dışarıdan tek bir fotoğrafı analiz etmek için:

   python demo_showcase.py --image dosya_yolu.jpg

### B. Sıfırdan Eğitim Yapmak İsteyenler İçin (13.1 GB SH17 Veri Seti İle)

Modelleri baştan eğitmek isterseniz Kaggle üzerinden **SH17 Dataset for PPE Detection** veri setini indirip `data/raw/sh17/` klasörüne çıkarttıktan sonra şu komutları çalıştırabilirsiniz:

   python main_pipeline.py --mode train
   python src/visualizer.py
   python demo_showcase.py

---

## 4. Klasör ve Dosya Yapısı

* `configs/params.py` : HSV renk sınırları, HOG ve SVM hiperparametre ayarları
* `src/data_loader.py` : SH17 XML/YOLO etiket okuyucu ve %80/%20 ayrım modülü
* `src/hsv_contour.py` : HSV renk maskeleme, morfoloji ve kontur öznitelik çıkarımı
* `src/hog_models.py` : HOG + HSV birleştirici, SVM/RF/k-NN eğitimi ve `.joblib` kaydı
* `src/haar_detector.py` : Haar Cascade yüz/bölge tespiti ve performans analizi
* `src/hazard_analyzer.py` : El aleti (`tools`) ve eksik KKD bazlı potansiyel tehlike analizi
* `src/visualizer.py` : Sunum için 6 detaylı grafik ve görsel kanıt üretici
* `demo_showcase.py` : Jüri sunumu için interaktif canlı analiz kontrol paneli
* `main_pipeline.py` : Eğitim (`--mode train`) ve Tekil Tahmin (`--mode predict`) komuta merkezi