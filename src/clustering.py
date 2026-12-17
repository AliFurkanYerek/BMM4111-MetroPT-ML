"""Kümeleme: K-means ile kompresörün çalışma rejimlerini bulma (hedef kullanılmaz)."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score

from .config import SEED, save_table
from .split import make_preprocessor

PROFILE_COLS = ["TP2_mean", "TP3_mean", "H1_mean", "DV_pressure_mean", "Motor_current_mean", "Motor_current_std",
                "COMP", "DV_eletric", "MPG", "Towers", "LPS"]


def scale(X):
    """K-means Öklid uzaklığı kullandığı için ölçekleme şart: sayısallar StandardScaler, kategorikler one-hot.

    Kümelemede hedef ve test kümesi olmadığı için ölçekleyici tüm veriye uygulanır (sızıntı söz konusu değil).
    """
    return make_preprocessor().fit_transform(X)


def choose_k(Xc, ks=range(2, 11), sample=10000):
    """Her k için SSE (dirsek) ve ortalama silhouette. Silhouette O(n²) olduğu için örneklem üzerinde."""
    rng = np.random.RandomState(SEED)
    sil_idx = rng.choice(len(Xc), sample, replace=False)
    sse, sil = [], []
    for k in ks:
        km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xc)
        sse.append(km.inertia_)
        sil.append(silhouette_score(Xc[sil_idx], km.labels_[sil_idx]))
    table = pd.DataFrame({"k": list(ks), "SSE": np.round(sse, 0), "silhouette": np.round(sil, 3)})
    return save_table(table, "kmeans_k_secimi.csv"), sil_idx


def fit_kmeans(Xc, k):
    return KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(Xc)


def cluster_profiles(data, labels):
    """Her kümenin ortalama sensör değerleri ve baskın kompresör durumu.

    Son iki sütun (yağ sıcaklığı ve arıza oranı) kümelemede KULLANILMADI; yalnız yorum için sonradan eklendi.
    """
    d = data.assign(cluster=labels)
    prof = d.groupby("cluster")[PROFILE_COLS].mean().round(2)
    prof.insert(0, "n", d["cluster"].value_counts().sort_index())
    prof["baskın_state"] = d.groupby("cluster")["state"].agg(lambda s: s.mode().iloc[0])
    prof["Oil_temp_ort (*)"] = d.groupby("cluster")["Oil_temperature"].mean().round(1)
    prof["arıza_oranı (*)"] = d.groupby("cluster")["failure"].mean().round(3)
    return save_table(prof, "kume_profilleri.csv", index=True)


def pca_2d(Xc_sample):
    """Görselleştirme için 2 boyuta indirme."""
    return PCA(n_components=2, random_state=SEED).fit_transform(Xc_sample)
