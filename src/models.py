"""Referans modeller ve karşılaştırılan yöntemler."""
from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.neighbors import KNeighborsRegressor

from .config import RANDOM_STATE


class MedianRegressor(RegressorMixin, BaseEstimator):
    """Referans 1: her ilana eğitimdeki medyan fiyatı tahmin eder."""

    def fit(self, X, y):
        self.model_ = DummyRegressor(strategy="median").fit(np.zeros((len(y), 1)), y)
        return self

    def predict(self, X):
        return self.model_.predict(np.zeros((len(X), 1)))


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Referans 2: aynı oda tipi ve kişi kapasitesindeki ilanların medyan fiyatı.

    Grup eğitimde yoksa yalnızca oda tipinin, o da yoksa genel medyan kullanılır.
    """

    def __init__(self, keys=("room_type", "accommodates")):
        self.keys = keys

    def fit(self, X, y):
        frame = X[list(self.keys)].copy()
        frame["_y"] = np.asarray(y, dtype=float)
        self.full_ = frame.groupby(list(self.keys))["_y"].median()
        self.first_ = frame.groupby(self.keys[0])["_y"].median()
        self.global_ = float(np.median(frame["_y"]))
        return self

    def predict(self, X):
        keys = pd.MultiIndex.from_frame(X[list(self.keys)])
        pred = pd.Series(self.full_.reindex(keys).to_numpy(), index=X.index)
        pred = pred.fillna(X[self.keys[0]].map(self.first_))
        return pred.fillna(self.global_).to_numpy()


def method_models() -> dict:
    """Karşılaştırılan dört yöntem, varsayılana yakın makul ayarlarla."""
    return {
        "ridge": Ridge(alpha=1.0),
        "knn": KNeighborsRegressor(n_neighbors=15, weights="distance", n_jobs=-1),
        "random_forest": RandomForestRegressor(n_estimators=300, min_samples_leaf=2, max_features=0.33,
                                               n_jobs=-1, random_state=RANDOM_STATE),
        "lightgbm": LGBMRegressor(n_estimators=600, learning_rate=0.03, num_leaves=31,
                                  min_child_samples=20, subsample=0.8, subsample_freq=1,
                                  colsample_bytree=0.8, random_state=RANDOM_STATE, verbose=-1,
                                  n_jobs=-1),
    }


SEARCH_SPACES = {
    "ridge": {"alpha": [0.01, 0.1, 1, 3, 10, 30, 100, 300, 1000]},
    "knn": {"n_neighbors": [5, 10, 15, 25, 40, 60], "weights": ["uniform", "distance"]},
    "random_forest": {"min_samples_leaf": [1, 2, 5, 10], "max_features": [0.2, 0.33, 0.5, 1.0],
                      "max_depth": [None, 20, 40]},
    "lightgbm": {"num_leaves": [15, 31, 63, 127], "min_child_samples": [10, 20, 40, 80],
                 "learning_rate": [0.02, 0.03, 0.05], "n_estimators": [300, 600, 1000],
                 "reg_lambda": [0, 1, 5], "colsample_bytree": [0.5, 0.8, 1.0]},
}
