"""Regresyon: yağ sıcaklığı (Oil_temperature, °C) tahmini.

Birincil ölçüt RMSE. Model seçimi yalnız eğitim kümesinde gün-gruplu GroupKFold(5) ile yapılır.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_absolute_percentage_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, cross_validate
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline

from .config import SEED, save_table
from .split import INNER_REG_CV, make_preprocessor


def models():
    """Model adı -> (pipeline, hiperparametre ızgarası)."""
    return {
        "Baseline": (Pipeline([("prep", make_preprocessor()), ("reg", DummyRegressor(strategy="mean"))]), None),
        "Ridge": (Pipeline([("prep", make_preprocessor()), ("reg", Ridge())]),
                  {"reg__alpha": [0.1, 1, 10, 100]}),
        "Random Forest": (Pipeline([("prep", make_preprocessor()),
                                    ("reg", RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED))]),
                          {"reg__max_depth": [8, 16, None], "reg__min_samples_leaf": [1, 10]}),
        "ANN (MLP)": (Pipeline([("prep", make_preprocessor()),
                                ("reg", MLPRegressor(max_iter=300, early_stopping=True, random_state=SEED))]),
                      {"reg__hidden_layer_sizes": [(32,), (64, 32)], "reg__alpha": [1e-4, 1e-2]}),
    }


def scores(model, X, y):
    """MAE, MSE, RMSE, R² ve MAPE (%)."""
    p = model.predict(X)
    mse = mean_squared_error(y, p)
    return dict(MAE=mean_absolute_error(y, p), MSE=mse, RMSE=np.sqrt(mse), R2=r2_score(y, p),
                MAPE=100 * mean_absolute_percentage_error(y, p))


def fit_model(name, sp, results):
    """Bir modeli yalnız eğitim kümesinde gruplu CV ile ayarlar ve results sözlüğüne ekler."""
    pipe, grid = models()[name]
    if grid:
        gs = GridSearchCV(pipe, grid, scoring="neg_root_mean_squared_error", cv=INNER_REG_CV, n_jobs=-1)
        gs.fit(sp.X_train, sp.yr_train, groups=sp.g_train)
        model, cv_rmse, params = gs.best_estimator_, -gs.best_score_, gs.best_params_
    else:
        cv = cross_validate(pipe, sp.X_train, sp.yr_train, groups=sp.g_train, cv=INNER_REG_CV,
                            scoring="neg_root_mean_squared_error")
        model, cv_rmse, params = clone(pipe).fit(sp.X_train, sp.yr_train), -cv["test_score"].mean(), {}
    results[name] = dict(model=model, cv_rmse=cv_rmse, params=params, train=scores(model, sp.X_train, sp.yr_train))
    print(f"{name}: CV-RMSE = {cv_rmse:.3f} | Eğitim-RMSE = {results[name]['train']['RMSE']:.3f} | "
          f"Seçilen ayar: {params or '-'}")


COMMENTS = {
    "Baseline": "R²≈0 (tanım gereği); referans",
    "Ridge": "Eğitim ve test R² düşük → eksik uyum (ilişki doğrusal değil)",
    "Random Forest": "Test'te en iyi; eğitim–test farkı büyük → aşırı uyum var",
    "ANN (MLP)": "Eğitim≈test, dengeli; hata RF'den büyük",
}


def results_table(sp, results):
    """Test değerlendirmesi + ödev formatındaki tablo (hücreler: eğitim / test)."""
    rows = []
    for n, r in results.items():
        r["test"] = scores(r["model"], sp.X_test, sp.yr_test)
        row = {"Model": n, "CV (RMSE)": round(r["cv_rmse"], 2)}
        for k in ["MAE", "MSE", "RMSE", "R2", "MAPE"]:
            row["R²" if k == "R2" else k] = f"{r['train'][k]:.2f} / {r['test'][k]:.2f}"
        row["Yorum"] = COMMENTS[n]
        row["Seçilen ayar"] = str(r["params"]) if r["params"] else "-"
        rows.append(row)
    return save_table(pd.DataFrame(rows), "regresyon_tablosu.csv")
