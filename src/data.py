"""Veri yükleme, veri kalitesi analizi, 5 dakikalık pencereleme ve aykırı değer analizi."""
import os
import urllib.request
import zipfile

import numpy as np
import pandas as pd

from .config import AGG_CSV, ANALOG, DIGITAL, FAILURES, RAW_CSV, RES_DIR, UCI_ZIP, save_table


# ---------------------------------------------------------------- ham veri
def download_raw():
    """Ham veriyi UCI'den indirir ve data/ klasörüne açar."""
    print("Ham veri UCI'den indiriliyor (~70 MB zip)...")
    zip_path = os.path.join(os.path.dirname(RAW_CSV), "metropt3.zip")
    urllib.request.urlretrieve(UCI_ZIP, zip_path)
    with zipfile.ZipFile(zip_path) as z:
        name = [n for n in z.namelist() if n.endswith(".csv")][0]
        with z.open(name) as src, open(RAW_CSV, "wb") as dst:
            dst.write(src.read())


def load_raw():
    """Ham CSV'yi zaman indeksli DataFrame olarak döndürür; dosya yoksa None."""
    if not os.path.exists(RAW_CSV):
        return None
    raw = pd.read_csv(RAW_CSV)
    raw = raw.drop(columns=[c for c in raw.columns if c.startswith("Unnamed")])
    raw["timestamp"] = pd.to_datetime(raw["timestamp"])
    return raw.set_index("timestamp").sort_index()


def raw_quality(raw):
    """Ham verinin kalite özeti ve betimsel istatistikleri.

    Ham veri varsa hesaplayıp results/ klasörüne kaydeder; yoksa (ör. Colab) kayıtlı CSV'leri okur.
    """
    quality_path = os.path.join(RES_DIR, "ham_veri_kalite.csv")
    describe_path = os.path.join(RES_DIR, "raw_describe.csv")
    if raw is None:
        return (pd.read_csv(quality_path, index_col=0).iloc[:, 0],
                pd.read_csv(describe_path, index_col=0))

    gaps = raw.index.to_series().diff().dt.total_seconds()
    q = {
        "kayit_sayisi": len(raw),
        "sensor_sayisi": raw.shape[1],
        "baslangic": str(raw.index.min()),
        "bitis": str(raw.index.max()),
        "ornekleme_araligi_medyan_sn": gaps.median(),
        "eksik_deger": int(raw.isna().sum().sum()),
        "tekrarli_zaman_damgasi": int(raw.index.duplicated().sum()),
        "10dk_ustu_bosluk_sayisi": int((gaps > 600).sum()),
        "toplam_bosluk_saat": round(gaps[gaps > 600].sum() / 3600, 1),
    }
    for c in ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs"]:
        q[f"negatif_kayit_orani_{c}"] = round(float((raw[c] < 0).mean()), 3)
    quality = pd.Series(q, name="deger")
    quality.index.name = "olcut"
    save_table(quality.to_frame(), "ham_veri_kalite.csv", index=True)

    describe = raw.describe().T[["mean", "std", "min", "max"]].round(3)
    save_table(describe, "raw_describe.csv", index=True)
    return quality, describe


# ---------------------------------------------------------------- pencereleme
def make_windows(raw):
    """10 sn'lik ham kayıtları 5 dakikalık pencerelere indirger.

    - Analog sensörler: pencere ortalaması (seviye) ve standart sapması (dalgalanma)
    - Dijital sinyaller: pencere içindeki çoğunluk değeri (0/1)
    - state: motor akımından türetilen kompresör durumu (en sık görülen)
    - 20'den az kayıt içeren (kayıt boşluğuna denk gelen) pencereler atılır; tam pencere = 30 kayıt
    - failure: pencere bakım raporundaki arıza aralıklarından birinde mi (0/1)
    """
    r = raw.copy()
    # Veri açıklaması: ~0 A kapalı, ~4 A yüksüz, ~7 A yüklü, ~9 A kalkış
    r["state_code"] = pd.cut(r["Motor_current"], [-np.inf, 1, 5.5, 8, np.inf], labels=False)
    g = r.resample("5min")
    w = pd.concat([
        g[ANALOG].mean().add_suffix("_mean"),
        g[ANALOG].std().add_suffix("_std"),
        (g[DIGITAL].mean() >= 0.5).astype(int),
        g["state_code"].agg(lambda s: s.mode().iloc[0] if len(s) else np.nan).rename("state"),
        g["Oil_temperature"].mean(),
        g["TP2"].count().rename("n_records"),
    ], axis=1)
    w = w[w["n_records"] >= 20]
    w["state"] = w["state"].map({0: "off", 1: "offload", 2: "load", 3: "start"})
    w["failure"] = 0
    for s, e in FAILURES:
        w.loc[s:e, "failure"] = 1
    w.index.name = "timestamp"
    return w


def load_windows(raw=None):
    """5 dakikalık pencere verisini döndürür.

    Sıra: data/metropt_5min.csv varsa onu okur; yoksa ham veriden üretip kaydeder;
    ham veri de yoksa UCI'den indirir.
    """
    if os.path.exists(AGG_CSV):
        return pd.read_csv(AGG_CSV, parse_dates=["timestamp"], index_col="timestamp")
    if raw is None:
        if not os.path.exists(RAW_CSV):
            download_raw()
        raw = load_raw()
    data = make_windows(raw)
    data.to_csv(AGG_CSV)
    return data


# ---------------------------------------------------------------- özet ve aykırı değerler
def window_summary(data):
    """Sınıf dağılımı, kompresör durumu dağılımı ve sabit sütunlar."""
    classes = pd.DataFrame({"adet": data["failure"].value_counts(),
                            "oran": data["failure"].value_counts(normalize=True).round(4)})
    states = data["state"].value_counts()
    constant_cols = [c for c in data.columns if data[c].nunique() == 1]
    return classes, states, constant_cols


def outlier_table(data):
    """IQR kuralına göre her sayısal sütunun aykırı oranı ve aykırıların ne kadarının arıza olduğu."""
    cols = [c for c in data.columns if c.endswith("_mean") or c.endswith("_std")] + ["Oil_temperature"]
    q1, q3 = data[cols].quantile(0.25), data[cols].quantile(0.75)
    iqr = q3 - q1
    is_out = (data[cols] < q1 - 1.5 * iqr) | (data[cols] > q3 + 1.5 * iqr)
    table = pd.DataFrame({
        "aykiri_orani": is_out.mean().round(3),
        "aykirilarda_ariza_orani": [data.loc[is_out[c], "failure"].mean().round(3) if is_out[c].any() else 0
                                    for c in cols],
    })
    return save_table(table, "aykiri_degerler.csv", index=True)
