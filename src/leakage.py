"""Veri sızıntısı denetimi: kontrol listesi ve rastgele bölme / gün-gruplu bölme deneyi."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from .config import FEATURES, SEED, save_table


def checklist(sp, clf_results, reg_results):
    """Deney tasarımındaki sızıntı önlemlerini otomatik olarak kontrol eder."""
    checks = {
        "Eğitim ve test günleri ayrık": set(sp.groups[sp.train_idx]).isdisjoint(sp.groups[sp.test_idx]),
        "Ön işleme modelle aynı Pipeline içinde (sınıflandırma)":
            all("prep" in r["model"].named_steps for r in clf_results.values()),
        "Ön işleme modelle aynı Pipeline içinde (regresyon)":
            all("prep" in r["model"].named_steps for r in reg_results.values()),
        "Oversampling pipeline içinde (yalnız eğitim katmanına)": "ros" in clf_results["ANN (MLP)"]["model"].named_steps,
        "failure hiçbir X'te yok": "failure" not in FEATURES,
        "Oil_temperature hiçbir X'te yok": "Oil_temperature" not in FEATURES,
        "Tarih/saat özellik olarak kullanılmadı": not any("time" in c.lower() or "date" in c.lower() for c in FEATURES),
    }
    return pd.Series(checks, name="Sağlandı mı?").to_frame()


def random_vs_grouped(sp, rf_model):
    """Aynı RF ayarlarını (CV'nin seçtiği sığ model ve sınırsız derinlikli model) iki protokolle değerlendirir:
    yanlış protokol (gruplamadan rastgele %80/%20 satır bölmesi) ve kullanılan gün-gruplu bölme.
    """
    Xr_tr, Xr_te, yr_tr, yr_te = train_test_split(sp.X, sp.y_clf, test_size=0.2, stratify=sp.y_clf,
                                                  random_state=SEED)
    rows = []
    for label, depth in [("RF, max_depth=4 (CV'nin seçtiği)", 4), ("RF, sınırsız derinlik (ezberlemeye yatkın)", None)]:
        m = clone(rf_model).set_params(clf__max_depth=depth)
        rows.append({
            "Model": label,
            "Rastgele satır bölmesi (sızıntılı)": f1_score(yr_te, clone(m).fit(Xr_tr, yr_tr).predict(Xr_te)),
            "Gün-gruplu bölme (kullanılan)": f1_score(sp.yc_test, clone(m).fit(sp.X_train, sp.yc_train).predict(sp.X_test)),
        })
    return save_table(pd.DataFrame(rows).round(3), "sizinti_deneyi.csv")
