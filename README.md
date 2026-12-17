# MetroPT-3: Kompresör Arıza Tespiti, Yağ Sıcaklığı Tahmini ve Çalışma Rejimi Kümeleme

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/AliFurkanYerek/BMM4111-MetroPT-ML/blob/main/MetroPT_ML_Odev.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.7-orange)

**BMM4111 Makine Öğrenmesi — Dönem Ödevi** · Balıkesir Üniversitesi, Bilgisayar Mühendisliği

Bir metro treninin hava kompresöründen toplanan sensör verisi üzerinde, aynı veri kümesinden doğan üç
makine öğrenmesi problemi uçtan uca çözülmüştür:

| Görev | Soru | Hedef | Yöntemler |
|---|---|---|---|
| **Sınıflandırma** | Bu 5 dakikada hava kaçağı arızası var mı? | `failure` (0/1, %2 pozitif) | Baseline, Karar Ağacı, Random Forest, ANN (MLP) |
| **Regresyon** | Kompresör yağı kaç derece? | `Oil_temperature` (°C) | Baseline, Ridge, Random Forest, ANN (MLP) |
| **Kümeleme** | Etiket olmadan hangi çalışma rejimleri var? | — | K-means (dirsek + silhouette) |

> Yazar: **Ad Soyad** — Öğrenci No: **..........**

---

## Sonuçlar (test kümesi)

| Görev | Baseline | En iyi model | Sonuç |
|---|---|---|---|
| Sınıflandırma | F1 = 0,00 (accuracy %97,5) | Karar Ağacı / Random Forest | F1 = 0,61, recall = 0,97–1,00, RF PR-AUC = 0,96 |
| Regresyon | RMSE = 6,48 °C, R² ≈ 0 | Random Forest | RMSE = 2,42 °C, R² = 0,85 |
| Kümeleme | — | K-means, k = 3 | Silhouette = 0,51; bir küme arıza pencerelerinin neredeyse tamamını içeriyor |

**Öne çıkan bulgular**
- Dengesiz veride accuracy yanıltıcı: hiçbir arıza bulamayan baseline %97,5 accuracy alıyor.
- Zaman serisinde **rastgele satır bölmesi sızıntı yaratıyor**: derin Random Forest rastgele bölmede F1 = 0,96
  görünürken, gün-gruplu (doğru) bölmede 0,69.
- Model, eğitimde görmediği farklı imzalı bir arızayı (#4, 15 Temmuz) yakalayamıyor. Kümeleme ise hiç etiket
  kullanmadan arızalı davranışı ayrı bir küme olarak buluyor.

<p align="center">
  <img src="figures/05_karmasiklik_matrisleri.png" width="100%"><br>
  <img src="figures/03_agac_asiri_uyum.png" width="45%"> <img src="figures/07_gercek_tahmin.png" width="53%"><br>
  <img src="figures/08_k_secimi.png" width="60%">
</p>

---

## Veri kümesi
- **MetroPT-3 Dataset** — UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset
- Veloso, B., Ribeiro, R.P., Pereira, P.M., Gama, J. *The MetroPT dataset for predictive maintenance.*
  Scientific Data 9, 764 (2022). DOI: [10.1038/s41597-022-01877-3](https://doi.org/10.1038/s41597-022-01877-3)
- Porto metrosundaki bir trenin hava üretim ünitesi (APU) kompresörü, Şubat–Eylül 2020; ~10 sn aralıklı
  **1.516.948 kayıt**, **15 sensör** (7 analog, 8 dijital). Arıza etiketleri şirketin bakım raporundaki
  **4 hava kaçağı** olayından türetilmiştir.

Ham CSV (~208 MB) GitHub sınırını aştığı için depoda yoktur. Notebook, ham veriden üretilmiş
**5 dakikalık pencere verisini** (`data/metropt_5min.csv`, 50.395 satır) kullanır. Ayrıntılar: [data/README.md](data/README.md).

## Yöntem özeti
1. **Veri tanıma:** eksik/tekrarlı kayıt, zaman boşlukları (~901 saat), negatif basınç ofsetleri, IQR ile aykırı değerler.
2. **Özellikler:** 6 analog sensörün pencere ortalaması ve standart sapması (12 sayısal), 7 dijital sinyal ve
   motor akımından türetilen kompresör durumu (8 kategorik).
3. **Deney tasarımı:** takvim günü gruplu, stratified eğitim/test bölmesi (%80/%20). Ön işleme (`StandardScaler`,
   `OneHotEncoder`) ve aşırı örnekleme `Pipeline` içinde. Model seçimi yalnız eğitimde gruplu çapraz doğrulama ile.
4. **Dengesizlik:** `class_weight="balanced"` ve pipeline içinde `RandomOverSampler`. Birincil ölçüt arıza sınıfı F1.
5. **Aşırı/eksik uyum:** ağaç derinliği ve ANN mimarisi/düzenlileştirmesi için eğitim–CV karşılaştırması.
6. **Sızıntı denetimi:** kontrol listesi ve rastgele bölme / gruplu bölme deneyi.
7. **Yeniden üretilebilirlik:** tüm rastgele işlemler `SEED = 42`.

## Depo yapısı
```
.
├── MetroPT_ML_Odev.ipynb   # Açıklamalı defter: modülleri adım adım çağırır, sonuçları yorumlar (Colab)
├── main.py                 # Tüm çalışmayı notebook olmadan baştan sona çalıştırır
├── src/
│   ├── config.py           # Sabitler: yollar, SEED, sensör listeleri, arıza raporu, özellikler
│   ├── data.py             # Veri yükleme, veri kalitesi, 5 dk pencereleme, aykırı değerler
│   ├── split.py            # Gün-gruplu stratified bölme, ön işleme pipeline'ı, iç CV
│   ├── classification.py   # Sınıflandırma modelleri, CV ile seçim, test değerlendirmesi, ek analizler
│   ├── regression.py       # Regresyon modelleri, CV ile seçim, sonuç tablosu
│   ├── clustering.py       # Ölçekleme, k seçimi, K-means, küme profilleri
│   ├── leakage.py          # Sızıntı kontrol listesi ve rastgele/gruplu bölme deneyi
│   ├── plots.py            # Tüm grafikler
│   └── summary.py          # Üç görevin özet tablosu
├── data/
│   ├── metropt_5min.csv    # 5 dakikalık pencere verisi
│   └── README.md           # Veri kaynağı ve sütun açıklamaları
├── figures/                # Üretilen grafikler (PNG)
├── results/                # Üretilen tablolar (CSV)
├── .vscode/                # VS Code ayarları, görevleri ve çalıştırma yapılandırması
├── requirements.txt
└── README.md
```

## Çalıştırma

### Google Colab
1. Yukarıdaki **Open in Colab** rozetine tıklayın.
2. İlk kod hücresindeki `REPO_URL` değerinin bu depo olduğundan emin olun.
3. *Runtime → Run all*. İlk hücre depoyu klonlar ve eksik paketi kurar.

### Yerel (VS Code / Jupyter)
```bash
git clone https://github.com/AliFurkanYerek/BMM4111-MetroPT-ML.git
cd BMM4111-MetroPT-ML
python -m venv .venv
.venv\Scripts\activate          # Linux/macOS: source .venv/bin/activate
pip install -r requirements.txt
```
- **Script olarak:** `python main.py` — tüm adımları çalıştırır, grafikleri `figures/`, tabloları `results/` klasörüne yazar.
- **VS Code:** klasörü açın, *Python* ve *Jupyter* eklentilerini kurun.
  - Notebook: **.venv** kernel'ını seçip **Run All**.
  - Script: `F5` → *main.py'yi çalıştır*.
  - `Ctrl+Shift+B` notebook'u baştan çalıştırıp çıktıları kaydeder.
- **Jupyter:** `jupyter notebook MetroPT_ML_Odev.ipynb`

Tam çalışma yaklaşık 5–10 dakika sürer.

## Lisans ve atıf
Veri kümesi UCI Machine Learning Repository üzerinden yayımlanmıştır. Kullanırken yukarıdaki makaleye atıf yapınız.
Bu depodaki kod ders ödevi kapsamında hazırlanmıştır.
