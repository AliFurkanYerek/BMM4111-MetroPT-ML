"""Tüm grafikler. Her fonksiyon grafiği figures/ klasörüne kaydeder ve Figure nesnesini döndürür."""
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import ConfusionMatrixDisplay, r2_score

from .config import FAILURES, save_fig


def time_series(data):
    fig, axes = plt.subplots(4, 1, figsize=(13, 9), sharex=True)
    for ax, col in zip(axes, ["TP2_mean", "Reservoirs_mean", "Motor_current_mean", "Oil_temperature"]):
        ax.plot(data.index, data[col], lw=0.3, color="#2a6fbb")
        for s, e in FAILURES:
            ax.axvspan(pd.Timestamp(s), pd.Timestamp(e), color="red", alpha=0.3)
        ax.set_ylabel(col, fontsize=9)
    axes[0].set_title("5 dk ortalama sensör değerleri (kırmızı: raporlanan hava kaçağı arızaları)")
    save_fig(fig, "01_zaman_serisi.png")
    return fig


def distributions(data):
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    data.boxplot(column="TP2_mean", by="failure", ax=axes[0])
    data.boxplot(column="Motor_current_mean", by="failure", ax=axes[1])
    data["Oil_temperature"].hist(bins=60, ax=axes[2])
    axes[2].set_title("Oil_temperature dağılımı")
    fig.suptitle("")
    save_fig(fig, "02_dagilimlar.png")
    return fig


def tree_overfitting(dt_tab):
    d1 = dt_tab[dt_tab.min_samples_leaf == 1]
    labels = [str(int(d)) if pd.notna(d) else "sınırsız" for d in d1.max_depth]
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(labels, d1.egitim_F1, "o-", label="Eğitim F1")
    ax.plot(labels, d1.CV_F1, "s-", label="CV F1")
    ax.set_xlabel("max_depth (model karmaşıklığı)"); ax.set_ylabel("F1"); ax.set_ylim(0, 1.05)
    ax.set_title("Karar ağacı: karmaşıklık arttıkça aşırı uyum"); ax.legend()
    save_fig(fig, "03_agac_asiri_uyum.png")
    return fig


def ann_trials(ann_tab):
    lbl = [f"{h}\nα={a:g}" for h, a in zip(ann_tab.gizli_katman, ann_tab.alpha)]
    x = np.arange(len(lbl))
    fig, ax = plt.subplots(figsize=(8, 3.8))
    ax.bar(x - 0.2, ann_tab.egitim_F1, 0.4, label="Eğitim F1")
    ax.bar(x + 0.2, ann_tab.CV_F1, 0.4, label="CV F1")
    ax.set_xticks(x); ax.set_xticklabels(lbl, fontsize=8)
    ax.set_ylabel("F1"); ax.set_title("ANN mimari / alpha denemesi"); ax.legend()
    save_fig(fig, "04_ann_deneme.png")
    return fig


def confusion_matrices(matrices):
    fig, axes = plt.subplots(1, len(matrices), figsize=(17, 4))
    for ax, (name, cm) in zip(axes, matrices.items()):
        ConfusionMatrixDisplay(cm, display_labels=["Normal", "Arıza"]).plot(ax=ax, colorbar=False, values_format="d")
        ax.set_title(name, fontsize=10); ax.grid(False)
    save_fig(fig, "05_karmasiklik_matrisleri.png")
    return fig


def feature_importance(imp):
    fig, ax = plt.subplots(figsize=(7, 4))
    imp.iloc[::-1].plot.barh(ax=ax, title="Random Forest özellik önemi (ilk 12)")
    save_fig(fig, "06_rf_ozellik_onemi.png")
    return fig


def actual_vs_predicted(sp, reg_results, names=("Ridge", "Random Forest", "ANN (MLP)")):
    fig, axes = plt.subplots(1, len(names), figsize=(16, 4.8))
    for ax, n in zip(axes, names):
        p = reg_results[n]["model"].predict(sp.X_test)
        ax.scatter(sp.yr_test, p, s=3, alpha=0.3)
        lo, hi = sp.yr_test.min(), sp.yr_test.max()
        ax.plot([lo, hi], [lo, hi], "r--", lw=1, label="ideal (y = ŷ)")
        ax.set_xlabel("Gerçek yağ sıcaklığı (°C)"); ax.set_ylabel("Tahmin (°C)")
        ax.set_title(f"{n} — test R² = {r2_score(sp.yr_test, p):.3f}"); ax.legend()
    save_fig(fig, "07_gercek_tahmin.png")
    return fig


def k_selection(k_table):
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(k_table.k, k_table.SSE, "o-"); axes[0].set_title("Dirsek yöntemi (SSE)"); axes[0].set_xlabel("k")
    axes[1].plot(k_table.k, k_table.silhouette, "o-", color="green")
    axes[1].set_title("Ortalama silhouette"); axes[1].set_xlabel("k")
    save_fig(fig, "08_k_secimi.png")
    return fig


def clusters_pca(Z, labels, k):
    fig, ax = plt.subplots(figsize=(6.5, 4.8))
    sc = ax.scatter(Z[:, 0], Z[:, 1], c=labels, s=3, cmap="tab10")
    ax.legend(*sc.legend_elements(), title="küme", fontsize=8)
    ax.set_title(f"K-means (k = {k}) — PCA ile 2 boyutlu görünüm (10 bin örnek)")
    ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
    save_fig(fig, "09_kumeler_pca.png")
    return fig
