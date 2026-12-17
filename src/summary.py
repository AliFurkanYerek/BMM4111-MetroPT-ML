"""Üç görevin sonuçlarını tek tabloda özetler."""
import pandas as pd

from .config import save_table


def summary_table(clf_results, reg_results, k_table, k):
    best_clf = max((n for n in clf_results if n != "Baseline"), key=lambda n: clf_results[n]["test_f1"])
    best_reg = min((n for n in reg_results if n != "Baseline"), key=lambda n: reg_results[n]["test"]["RMSE"])
    t = pd.DataFrame([
        {"Görev": "Sınıflandırma", "Ölçüt": "Test F1 (arıza)", "Baseline": round(clf_results["Baseline"]["test_f1"], 3),
         "En iyi model": best_clf, "Sonuç": round(clf_results[best_clf]["test_f1"], 3)},
        {"Görev": "Regresyon", "Ölçüt": "Test RMSE (°C)", "Baseline": round(reg_results["Baseline"]["test"]["RMSE"], 2),
         "En iyi model": best_reg, "Sonuç": round(reg_results[best_reg]["test"]["RMSE"], 2)},
        {"Görev": "Kümeleme", "Ölçüt": "Silhouette", "Baseline": "-",
         "En iyi model": f"K-means (k={k})", "Sonuç": round(k_table.silhouette.max(), 3)},
    ])
    return save_table(t, "ozet.csv")
