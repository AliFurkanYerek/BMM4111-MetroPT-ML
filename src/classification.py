"""Sınıflandırma: hava kaçağı arızası (failure) tespiti.

Birincil ölçüt arıza sınıfının F1 skorudur (sınıflar ~%2 / %98 dengesiz, accuracy yanıltıcı).
Model ve ayar seçimi yalnız eğitim kümesinde gün-gruplu çapraz doğrulama ile yapılır;
test kümesi yalnız evaluate_on_test() içinde kullanılır.
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import FAILURES, SEED, save_table
from .split import INNER_CLF_CV, make_preprocessor


# ---------------------------------------------------------------- modeller
def models():
    """Model adı -> (pipeline, hiperparametre ızgarası). Ön işleme her pipeline'ın içinde."""
    return {
        "Baseline": (
            Pipeline([("prep", make_preprocessor()), ("clf", DummyClassifier(strategy="most_frequent"))]),
            None),
        "Karar Ağacı": (
            Pipeline([("prep", make_preprocessor()),
                      ("clf", DecisionTreeClassifier(class_weight="balanced", random_state=SEED))]),
            {"clf__max_depth": [2, 4, 8, None], "clf__min_samples_leaf": [1, 20]}),
        "Random Forest": (
            Pipeline([("prep", make_preprocessor()),
                      ("clf", RandomForestClassifier(n_estimators=200, class_weight="balanced",
                                                     n_jobs=-1, random_state=SEED))]),
            {"clf__max_depth": [4, 8, None], "clf__min_samples_leaf": [1, 10]}),
        # MLP class_weight desteklemez: azınlık sınıfı pipeline İÇİNDE çoğaltılır (yalnız eğitim katmanına)
        "ANN (MLP)": (
            ImbPipeline([("prep", make_preprocessor()),
                         ("ros", RandomOverSampler(random_state=SEED)),
                         ("clf", MLPClassifier(max_iter=300, early_stopping=True, random_state=SEED))]),
            {"clf__hidden_layer_sizes": [(8,), (32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]}),
    }


def scores(model, X, y):
    """Accuracy, precision, recall ve F1 (arıza sınıfı)."""
    p = model.predict(X)
    return dict(acc=accuracy_score(y, p), prec=precision_score(y, p, zero_division=0),
                rec=recall_score(y, p, zero_division=0), f1=f1_score(y, p, zero_division=0))


def fit_model(name, sp, results):
    """Bir modeli yalnız eğitim kümesinde gruplu CV ile ayarlar ve results sözlüğüne ekler.

    Döndürür: GridSearchCV'nin tüm deneme sonuçları (ızgara yoksa None).
    """
    pipe, grid = models()[name]
    if grid:
        gs = GridSearchCV(pipe, grid, scoring="f1", cv=INNER_CLF_CV, n_jobs=-1, return_train_score=True)
        gs.fit(sp.X_train, sp.yc_train, groups=sp.g_train)
        model, cv_f1, params, cv_table = gs.best_estimator_, gs.best_score_, gs.best_params_, pd.DataFrame(gs.cv_results_)
    else:
        cv = cross_validate(pipe, sp.X_train, sp.yc_train, groups=sp.g_train, cv=INNER_CLF_CV, scoring="f1")
        model, cv_f1, params, cv_table = clone(pipe).fit(sp.X_train, sp.yc_train), cv["test_score"].mean(), {}, None
    train_f1 = scores(model, sp.X_train, sp.yc_train)["f1"]
    results[name] = dict(model=model, cv_f1=cv_f1, train_f1=train_f1, params=params)
    print(f"{name}: CV-F1 = {cv_f1:.3f} | Eğitim-F1 = {train_f1:.3f} | Seçilen ayar: {params or '-'}")
    return cv_table


# ---------------------------------------------------------------- deneme tabloları
def tree_depth_table(cv_table):
    """Karar ağacı: her ayar için eğitim ve CV F1 (aşırı uyum analizi)."""
    t = cv_table[["param_clf__max_depth", "param_clf__min_samples_leaf", "mean_train_score", "mean_test_score"]].copy()
    t.columns = ["max_depth", "min_samples_leaf", "egitim_F1", "CV_F1"]
    return save_table(t.round(3), "karar_agaci_deneme.csv")


def ann_table(cv_table):
    """ANN: her mimari/alpha için eğitim F1, CV F1 ve CV standart sapması."""
    t = cv_table[["param_clf__hidden_layer_sizes", "param_clf__alpha",
                  "mean_train_score", "mean_test_score", "std_test_score"]].copy()
    t.columns = ["gizli_katman", "alpha", "egitim_F1", "CV_F1", "CV_std"]
    return save_table(t.round(3), "ann_deneme.csv")


# ---------------------------------------------------------------- test değerlendirmesi
def evaluate_on_test(sp, results):
    """Seçilmiş modelleri test kümesinde BİR KEZ değerlendirir. Ayrıntılı metrik tablosu ve matrisleri döndürür."""
    detail, matrices = {}, {}
    for name, r in results.items():
        m = r["model"]
        p = m.predict(sp.X_test)
        cm = confusion_matrix(sp.yc_test, p, labels=[0, 1])
        d = scores(m, sp.X_test, sp.yc_test)
        r["test_f1"] = d["f1"]
        d["macro_f1"] = f1_score(sp.yc_test, p, average="macro")
        if name != "Baseline":
            prob = m.predict_proba(sp.X_test)[:, 1]
            d["ROC_AUC"] = roc_auc_score(sp.yc_test, prob)
            d["PR_AUC"] = average_precision_score(sp.yc_test, prob)
        d["TN"], d["FP"], d["FN"], d["TP"] = cm.ravel()
        detail[name], matrices[name] = d, cm
    table = pd.DataFrame(detail).T.round(3)
    return save_table(table, "siniflandirma_test_detay.csv", index=True), matrices


COMMENTS = {
    "Baseline": "Accuracy yüksek ama hiç arıza bulamıyor",
    "Karar Ağacı": "Sığ ağaç (CV seçti); eğitim≈test, aşırı uyum yok",
    "Random Forest": "Recall en yüksek; precision düşük (yanlış alarm)",
    "ANN (MLP)": "CV'de en iyi ama CV oynak; test diğerlerine yakın",
}


def results_table(results):
    """Ödev formatındaki tablo: Model | CV | Eğitim | Test | Yorum (ölçüt: arıza sınıfı F1)."""
    t = pd.DataFrame([{
        "Model": n, "Seçilen ayar": str(r["params"]) if r["params"] else "-",
        "CV": r["cv_f1"], "Eğitim": r["train_f1"], "Test": r["test_f1"], "Yorum": COMMENTS[n]}
        for n, r in results.items()]).round(3)
    return save_table(t, "siniflandirma_tablosu.csv")


# ---------------------------------------------------------------- ek analizler
def false_alarms(sp, model):
    """Test kümesinde yanlış alarm veren pencerelerin kompresör durumu ve günleri."""
    mask = (model.predict(sp.X_test) == 1) & (sp.yc_test == 0)
    fp = sp.data.iloc[sp.test_idx][mask]
    by_state = fp["state"].value_counts()
    by_day = pd.Series(fp.index.date).value_counts()
    return len(fp), by_state, by_day


def leave_one_event_out(sp, model):
    """Her arıza olayının tüm günlerini dışarıda bırakıp modeli aynı ayarlarla yeniden eğitir."""
    rows = []
    for k, (s, e) in enumerate(FAILURES, start=1):
        days = pd.date_range(pd.Timestamp(s).normalize(), pd.Timestamp(e).normalize(), freq="D").strftime("%Y-%m-%d")
        te = np.isin(sp.groups, days)
        m = clone(model).fit(sp.X[~te], sp.y_clf[~te])
        p, yt = m.predict(sp.X[te]), sp.y_clf[te]
        rows.append({"Dışarıdaki olay": f"#{k} ({s[:10]})", "arıza pencere": int(yt.sum()),
                     "Precision": precision_score(yt, p, zero_division=0), "Recall": recall_score(yt, p),
                     "F1": f1_score(yt, p, zero_division=0)})
    return save_table(pd.DataFrame(rows).round(3), "olay_disarida_birak.csv")


def event_profiles(sp):
    """Her arıza olayının ve normal pencerelerin ortalama sensör değerleri."""
    cols = ["TP2_mean", "H1_mean", "DV_pressure_mean", "Motor_current_mean", "LPS", "Oil_temperature"]
    prof = sp.data.assign(olay=sp.event_id).query("olay > 0").groupby("olay")[cols].mean().round(2)
    prof.loc["normal"] = sp.data.loc[sp.event_id == 0, cols].mean().round(2)
    return save_table(prof, "ariza_olay_profilleri.csv", index=True)


def feature_importance(model, top=12):
    """Random Forest özellik önemleri (en önemli `top` tanesi)."""
    imp = pd.Series(model.named_steps["clf"].feature_importances_,
                    index=model.named_steps["prep"].get_feature_names_out()).sort_values(ascending=False)
    imp = imp.head(top).round(3)
    save_table(imp.rename("onem").to_frame(), "rf_ozellik_onemi.csv", index=True)
    return imp
