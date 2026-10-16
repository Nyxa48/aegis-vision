Markdown
# TEML - İş Güvenliği ve KKD Analiz Hattı (Klasik Görüntü İşleme & ML)

SH17 veri seti üzerinde derin öğrenme kullanmadan Kişisel Koruyucu Donanım (Baret, Maske, Yelek) tespiti ve alet kullanımına bağlı potansiyel tehlike analizi yapan görüntü işleme projesi.

## Kullanılan Yöntemler
- **Renk Maskeleme:** HSV renk uzayı ve morfolojik filtreleme
- **Geometrik Çıkarım:** Kontur analizi (`Area`, `Perimeter`, `Circularity`, `Solidity`, `AspectRatio`, `Extent`)
- **Öznitelik Çıkarımı & Sınıflandırma:** HOG + (Linear/RBF SVM, Random Forest, k-NN) ve Haar Cascade

## Kurulum
1. Repoyu klonlayın ve dizine girin:
   ```bash
   git clone [https://github.com/Nyxa48/TEML.git](https://github.com/Nyxa48/TEML.git)
   cd TEML

## Gerekli kütüphaneleri yükleyin

**Bash**
pip install -r requirements.txt
SH17 veri setini indirip data/raw/sh17/ dizinine (images/, labels/, voc_labels/, train_files.txt, val_files.txt olacak şekilde) çıkartın.


Ardından `.gitignore` dosyasının en altına şu satırı ekle ki `.gitkeep` dosyaları engellenmesin:

```gitignore
!**/.gitkeep