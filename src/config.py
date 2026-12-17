"""Proje genelindeki sabitler: dosya yolları, tohum, sensör listeleri ve arıza raporu."""
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning, UndefinedMetricWarning

# --- Yeniden üretilebilirlik: tüm rastgele işlemler bu tohumu kullanır ---
SEED = 42

# --- Dosya yolları (proje kök klasörüne göre) ---
DATA_DIR = "data"
FIG_DIR = "figures"
RES_DIR = "results"
RAW_CSV = os.path.join(DATA_DIR, "MetroPT3(AirCompressor).csv")
AGG_CSV = os.path.join(DATA_DIR, "metropt_5min.csv")
UCI_ZIP = "https://archive.ics.uci.edu/static/public/791/metropt+3+dataset.zip"

# --- Sensörler ---
# Oil_temperature analog bir sensördür ama regresyon hedefi olduğu için özellik listesinde yoktur.
ANALOG = ["TP2", "TP3", "H1", "DV_pressure", "Reservoirs", "Motor_current"]
DIGITAL = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Pressure_switch", "Oil_level", "Caudal_impulses"]

# --- Şirketin bakım raporundaki hava kaçağı arızaları (veri açıklaması, "Failure Information") ---
FAILURES = [("2020-04-18 00:00", "2020-04-18 23:59"),
            ("2020-05-29 23:30", "2020-05-30 06:00"),
            ("2020-06-05 10:00", "2020-06-07 14:30"),
            ("2020-07-15 14:30", "2020-07-15 19:00")]

# --- Model özellikleri (pencere verisinden) ---
NUM = [f"{c}_mean" for c in ANALOG] + [f"{c}_std" for c in ANALOG]                   # 12 sayısal
CAT = ["COMP", "DV_eletric", "Towers", "MPG", "LPS", "Oil_level", "Caudal_impulses", "state"]  # 8 kategorik
FEATURES = NUM + CAT
CLF_TARGET = "failure"
REG_TARGET = "Oil_temperature"


def setup():
    """Klasörleri oluşturur, tohumu sabitler, uyarıları ve görüntü ayarlarını düzenler."""
    for d in (DATA_DIR, FIG_DIR, RES_DIR):
        os.makedirs(d, exist_ok=True)
    np.random.seed(SEED)
    warnings.filterwarnings("ignore", category=ConvergenceWarning)
    warnings.filterwarnings("ignore", category=UndefinedMetricWarning)  # baseline hiç pozitif tahmin etmeyince
    pd.set_option("display.width", 160)
    pd.set_option("display.max_columns", 40)
    plt.rcParams.update({"figure.dpi": 100, "axes.grid": True, "grid.alpha": 0.3})


def save_table(df, name, index=False):
    """Bir tabloyu results/ klasörüne UTF-8 CSV olarak kaydeder."""
    df.to_csv(os.path.join(RES_DIR, name), index=index, encoding="utf-8")
    return df


def save_fig(fig, name):
    """Bir grafiği figures/ klasörüne kaydeder."""
    fig.tight_layout()
    fig.savefig(os.path.join(FIG_DIR, name), dpi=120)
