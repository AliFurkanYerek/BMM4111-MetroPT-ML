# data/

| Dosya | Açıklama | GitHub'da? |
|---|---|---|
| `metropt_5min.csv` | Ham veriden üretilen 5 dakikalık pencere verisi (50.395 satır, ~14 MB). Notebook doğrudan bunu kullanır. | Evet |
| `MetroPT3(AirCompressor).csv` | UCI'deki ham veri (1.516.948 satır, ~208 MB). | Hayır (`.gitignore`), 100 MB sınırını aşıyor |

Ham veri kaynağı: https://archive.ics.uci.edu/dataset/791/metropt+3+dataset

`metropt_5min.csv` silinirse notebook onu ham veriden yeniden üretir; ham veri de yoksa UCI'den indirir.

## metropt_5min.csv sütunları
| Sütun | Açıklama |
|---|---|
| `timestamp` | Pencerenin başlangıç zamanı (5 dk) |
| `<sensör>_mean`, `<sensör>_std` | TP2, TP3, H1, DV_pressure, Reservoirs, Motor_current için pencere ortalaması ve standart sapması |
| `COMP`, `DV_eletric`, `Towers`, `MPG`, `LPS`, `Pressure_switch`, `Oil_level`, `Caudal_impulses` | Dijital sinyalin pencere içindeki çoğunluk değeri (0/1) |
| `state` | Motor akımından türetilen kompresör durumu: off / offload / load |
| `Oil_temperature` | Pencere ortalama yağ sıcaklığı (°C) — **regresyon hedefi** |
| `n_records` | Penceredeki ham kayıt sayısı (yalnız kalite filtresi, özellik değil) |
| `failure` | Pencere raporlanan hava kaçağı aralığında mı (0/1) — **sınıflandırma hedefi** |
