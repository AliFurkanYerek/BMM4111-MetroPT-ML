"""Tüm çalışmayı baştan sona çalıştırır: veri → sınıflandırma → regresyon → kümeleme → sızıntı denetimi.

Kullanım (proje kök klasöründe):
    python main.py

Grafikler figures/, tablolar results/ klasörüne kaydedilir. Açıklamalı adım adım sürüm: MetroPT_ML_Odev.ipynb
"""
import os

import matplotlib

matplotlib.use("Agg")  # pencere açmadan grafikleri dosyaya kaydet

from src import classification as clf
from src import clustering as clu
from src import data as dt
from src import leakage, plots
from src import regression as reg
from src.config import setup
from src.split import make_split, split_info
from src.summary import summary_table


def section(title):
    print("\n" + "=" * 70 + f"\n{title}\n" + "=" * 70)


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    setup()

    section("1. VERİ TANIMA")
    raw = dt.load_raw()
    quality, _ = dt.raw_quality(raw)
    print(quality.to_string())
    data = dt.load_windows(raw)
    classes, states, const_cols = dt.window_summary(data)
    print(f"\nPencere verisi: {data.shape}\n{classes}\n\nSabit sütunlar: {const_cols}")
    dt.outlier_table(data)
    plots.time_series(data); plots.distributions(data)

    section("2. DENEY TASARIMI")
    sp = make_split(data)
    print(split_info(sp))

    section("3. SINIFLANDIRMA")
    clf_results = {}
    clf.fit_model("Baseline", sp, clf_results)
    dt_tab = clf.tree_depth_table(clf.fit_model("Karar Ağacı", sp, clf_results))
    clf.fit_model("Random Forest", sp, clf_results)
    ann_tab = clf.ann_table(clf.fit_model("ANN (MLP)", sp, clf_results))
    plots.tree_overfitting(dt_tab); plots.ann_trials(ann_tab)
    _, matrices = clf.evaluate_on_test(sp, clf_results)
    plots.confusion_matrices(matrices)
    print("\n", clf.results_table(clf_results).to_string(index=False))
    rf = clf_results["Random Forest"]["model"]
    n_fp, fp_state, fp_day = clf.false_alarms(sp, rf)
    print(f"\nYanlış alarm: {n_fp} | durum: {fp_state.to_dict()} | en sık gün: {fp_day.head(3).to_dict()}")
    print("\n", clf.leave_one_event_out(sp, rf).to_string(index=False))
    clf.event_profiles(sp)
    plots.feature_importance(clf.feature_importance(rf))

    section("4. REGRESYON")
    reg_results = {}
    for name in reg.models():
        reg.fit_model(name, sp, reg_results)
    print("\n", reg.results_table(sp, reg_results).to_string(index=False))
    plots.actual_vs_predicted(sp, reg_results)

    section("5. KÜMELEME")
    Xc = clu.scale(sp.X)
    k_table, sil_idx = clu.choose_k(Xc)
    print(k_table.to_string(index=False))
    plots.k_selection(k_table)
    k = int(k_table.loc[k_table.silhouette.idxmax(), "k"])
    km = clu.fit_kmeans(Xc, k)
    print(f"\nSeçilen k = {k}\n", clu.cluster_profiles(sp.data, km.labels_).to_string())
    plots.clusters_pca(clu.pca_2d(Xc[sil_idx]), km.labels_[sil_idx], k)

    section("6. VERİ SIZINTISI DENETİMİ")
    print(leakage.checklist(sp, clf_results, reg_results).to_string())
    print("\n", leakage.random_vs_grouped(sp, rf).to_string(index=False))

    section("7. SONUÇ")
    print(summary_table(clf_results, reg_results, k_table, k).to_string(index=False))
    print("\nGrafikler: figures/   Tablolar: results/")


if __name__ == "__main__":
    main()
