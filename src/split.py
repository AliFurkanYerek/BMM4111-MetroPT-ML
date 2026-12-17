"""Özellik/hedef ayrımı, gün-gruplu stratified eğitim/test bölmesi ve ön işleme pipeline'ı."""
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import GroupKFold, StratifiedGroupKFold
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .config import CAT, CLF_TARGET, FAILURES, FEATURES, NUM, REG_TARGET, SEED


@dataclass
class Split:
    """Üç görevin ortak kullandığı veri ve bölme bilgisi."""
    data: pd.DataFrame        # pencere verisi (Pressure_switch çıkarılmış)
    X: pd.DataFrame           # özellikler (hedefler YOK)
    y_clf: np.ndarray         # sınıflandırma hedefi: failure
    y_reg: np.ndarray         # regresyon hedefi: Oil_temperature
    groups: np.ndarray        # grup = takvim günü
    event_id: np.ndarray      # pencere hangi arıza olayında (0 = normal); yalnız analiz için
    train_idx: np.ndarray
    test_idx: np.ndarray

    @property
    def X_train(self): return self.X.iloc[self.train_idx]
    @property
    def X_test(self): return self.X.iloc[self.test_idx]
    @property
    def g_train(self): return self.groups[self.train_idx]
    @property
    def yc_train(self): return self.y_clf[self.train_idx]
    @property
    def yc_test(self): return self.y_clf[self.test_idx]
    @property
    def yr_train(self): return self.y_reg[self.train_idx]
    @property
    def yr_test(self): return self.y_reg[self.test_idx]


def make_split(data):
    """Pressure_switch'i (sabit sütun) çıkarır, X/y'yi ayırır ve gün-gruplu stratified test bölmesi yapar.

    Aynı günün tüm pencereleri ya eğitimde ya testte olur (zaman serisi sızıntısını önler).
    StratifiedGroupKFold(5) içinden bir katman (~%20) test olarak ayrılır.
    """
    data = data.drop(columns=["Pressure_switch"])
    assert CLF_TARGET not in FEATURES and REG_TARGET not in FEATURES, "Hedef özellik listesinde olamaz!"
    X = data[FEATURES]
    y_clf = data[CLF_TARGET].values
    y_reg = data[REG_TARGET].values

    groups = np.asarray(data.index.strftime("%Y-%m-%d"))
    event_id = np.zeros(len(data), dtype=int)
    for i, (s, e) in enumerate(FAILURES):
        event_id[(data.index >= pd.Timestamp(s)) & (data.index <= pd.Timestamp(e))] = i + 1

    outer = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    train_idx, test_idx = next(outer.split(X, y_clf, groups))
    assert set(groups[train_idx]).isdisjoint(groups[test_idx]), "Aynı gün iki tarafta!"
    return Split(data, X, y_clf, y_reg, groups, event_id, train_idx, test_idx)


def split_info(sp):
    """Eğitim/test kümelerinin boyut ve arıza oranı özeti."""
    return pd.DataFrame({
        "pencere": [len(sp.train_idx), len(sp.test_idx)],
        "gün": [len(set(sp.groups[sp.train_idx])), len(set(sp.groups[sp.test_idx]))],
        "arıza_pencere": [int(sp.yc_train.sum()), int(sp.yc_test.sum())],
        "arıza_oranı": [round(sp.yc_train.mean(), 4), round(sp.yc_test.mean(), 4)],
    }, index=["Eğitim", "Test"])


def make_preprocessor():
    """Sayısallara StandardScaler, kategoriklere OneHotEncoder.

    Model ile aynı Pipeline içinde kullanıldığı için fit() yalnız eğitim verisinde çağrılır.
    """
    return ColumnTransformer([
        ("num", StandardScaler(), NUM),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CAT),
    ])


# Model seçimi için iç çapraz doğrulama (yalnız eğitim kümesinde, gün-gruplu)
INNER_CLF_CV = StratifiedGroupKFold(n_splits=3, shuffle=True, random_state=SEED)
INNER_REG_CV = GroupKFold(n_splits=5)
