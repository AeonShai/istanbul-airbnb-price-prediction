"""Ön işleme hattı. Her adım ablasyon için bir ayarla kapatılabilir.

Veriden bir şey öğrenen her adım (olanak listesi, nadir kategoriler, kırpma
sınırları, gereksiz sütunlar, doldurma değerleri, ölçek) yalnızca fit'e verilen
veriden öğrenir; çapraz doğrulamada bu, o katın eğitim kısmıdır.

Adımlar (ayar adı: ne yapar; kapatılınca ne olur):
- feature_engineering: olanak bayrakları, olanak sayısı, merkeze uzaklık; kapalıysa yalnızca kayıttaki özellikler
- rare_grouping: 10'dan az görülen kategorileri 'diger' yapar; kapalıysa olduğu gibi
- winsorize: sayısal özellikleri %1-%99 aralığına kırpar; kapalıysa dokunmaz
- drop_redundant: |Spearman ρ| >= 0,9 olan çiftlerden birini atar; kapalıysa hepsi kalır
- missing_indicator: boş değer için gösterge sütunu ekler; kapalıysa yalnızca medyanla doldurur
- encoding: 'onehot' ya da daha basit alternatif 'ordinal'
- scale: sayısal özellikleri standartlaştırır; kapalıysa ham ölçek
- log_target: model log fiyatı öğrenir; kapalıysa TL cinsinden
- trim_target: eğitimde log fiyatı IQR sınırları (1,5 x IQR) dışındaki satırları çıkarır; kapalıysa hepsiyle eğitir
"""
from __future__ import annotations

import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, TransformerMixin, clone
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor, make_column_selector
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .schema import feature_columns

LANDMARKS = {"taksim": (41.0370, 28.9850), "sultanahmet": (41.0054, 28.9768)}
STEPS = ("feature_engineering", "rare_grouping", "winsorize", "drop_redundant",
         "missing_indicator", "encoding", "scale", "log_target", "trim_target")


def _km(lat, lon, point):
    lat0, lon0 = np.radians(point[0]), np.radians(point[1])
    lat, lon = np.radians(lat), np.radians(lon)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def _slug(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")[:40]


class FeatureBuilder(TransformerMixin, BaseEstimator):
    """Kayıttaki özellikleri seçer; açıksa olanak ve uzaklık özelliklerini ekler.

    Olanak listesi hedefe bakmadan seçilir: eğitim kısmında en dengeli görülen
    (p(1-p) en büyük) n olanak.
    """

    def __init__(self, amenities: bool = True, distances: bool = True, n_amenities: int = 30):
        self.amenities = amenities
        self.distances = distances
        self.n_amenities = n_amenities

    def fit(self, X, y=None):
        self.base_columns_ = (feature_columns("sayisal") + feature_columns("ikili")
                              + feature_columns("kategorik"))
        self.amenities_ = []
        if self.amenities:
            n = len(X)
            counts = Counter(a for items in X["amenities_list"] for a in set(items))
            balance = {a: (c / n) * (1 - c / n) for a, c in counts.items()}
            self.amenities_ = sorted(balance, key=balance.get, reverse=True)[: self.n_amenities]
        return self

    def transform(self, X):
        out = X[self.base_columns_].copy()
        if self.amenities:
            items = X["amenities_list"].map(set)
            out["olanak_sayisi"] = X["amenities_list"].map(len).astype(float)
            for a in self.amenities_:
                out[f"olanak_{_slug(a)}"] = items.map(lambda s, a=a: a in s).astype(float)
        if self.distances:
            for name, point in LANDMARKS.items():
                out[f"{name}_km"] = _km(X["latitude"], X["longitude"], point)
            out["merkez_km"] = out[[f"{n}_km" for n in LANDMARKS]].min(axis=1)
        return out


class RareCategoryGrouper(TransformerMixin, BaseEstimator):
    def __init__(self, min_count: int = 10):
        self.min_count = min_count

    def fit(self, X, y=None):
        self.keep_ = {c: set(X[c].value_counts()[lambda s: s >= self.min_count].index)
                      for c in X.select_dtypes(include="object").columns}
        return self

    def transform(self, X):
        out = X.copy()
        if self.min_count > 0:
            for c, keep in self.keep_.items():
                out[c] = out[c].where(out[c].isin(keep) | out[c].isna(), "diger")
        return out


class Winsorizer(TransformerMixin, BaseEstimator):
    def __init__(self, enabled: bool = True, lower: float = 0.01, upper: float = 0.99):
        self.enabled = enabled
        self.lower = lower
        self.upper = upper

    def fit(self, X, y=None):
        num = X.select_dtypes(include="number")
        self.bounds_ = {c: (num[c].quantile(self.lower), num[c].quantile(self.upper))
                        for c in num.columns}
        return self

    def transform(self, X):
        out = X.copy()
        if self.enabled:
            for c, (lo, hi) in self.bounds_.items():
                out[c] = out[c].clip(lo, hi)
        return out


class RedundantDropper(TransformerMixin, BaseEstimator):
    def __init__(self, enabled: bool = True, threshold: float = 0.9):
        self.enabled = enabled
        self.threshold = threshold

    def fit(self, X, y=None):
        self.drop_ = []
        if self.enabled:
            num = X.select_dtypes(include="number")
            corr = num.corr(method="spearman").abs()
            for i, a in enumerate(corr.columns):
                if a in self.drop_:
                    continue
                for b in corr.columns[i + 1:]:
                    if b not in self.drop_ and corr.loc[a, b] >= self.threshold:
                        self.drop_.append(b)
        return self

    def transform(self, X):
        return X.drop(columns=self.drop_)


class SafeNames(TransformerMixin, BaseEstimator):
    """LightGBM özel karakterli sütun adlarını kabul etmediği için adları sadeleştirir."""

    def fit(self, X, y=None):
        return self

    def transform(self, X):
        out = X.copy()
        out.columns = [re.sub(r"[^0-9A-Za-z_]+", "_", str(c)) for c in X.columns]
        return out


class TargetTrimmer(RegressorMixin, BaseEstimator):
    """Eğitimde log hedefi IQR sınırları dışındaki satırları çıkarıp modeli kalanla eğitir.

    Tahmin ve değerlendirme her zaman bütün satırlarda yapılır.
    """

    def __init__(self, regressor=None, trim: bool = True, k: float = 1.5):
        self.regressor = regressor
        self.trim = trim
        self.k = k

    def fit(self, X, y):
        y = np.asarray(y, dtype=float)
        keep = np.ones(len(y), dtype=bool)
        if self.trim:
            ly = np.log(y)
            q1, q3 = np.percentile(ly, [25, 75])
            keep = (ly >= q1 - self.k * (q3 - q1)) & (ly <= q3 + self.k * (q3 - q1))
        self.keep_ = keep
        self.n_trimmed_ = int((~keep).sum())
        rows = np.flatnonzero(keep)
        self.regressor_ = clone(self.regressor).fit(X.iloc[rows], y[rows])
        return self

    def predict(self, X):
        return self.regressor_.predict(X)


def _identity(v):
    return v


def build_pipeline(model, *, feature_engineering=True, rare_grouping=True, winsorize=True,
                   drop_redundant=True, missing_indicator=True, encoding="onehot", scale=True,
                   log_target=True, trim_target=True) -> TargetTrimmer:
    numeric_steps = [("impute", SimpleImputer(strategy="median", add_indicator=missing_indicator))]
    if scale:
        numeric_steps.append(("scale", StandardScaler()))
    if encoding == "onehot":
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    elif encoding == "ordinal":
        encoder = OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1,
                                 encoded_missing_value=-1)
    else:
        raise ValueError(encoding)
    columns = ColumnTransformer(
        [("sayisal", Pipeline(numeric_steps), make_column_selector(dtype_include="number")),
         ("kategorik", Pipeline([("impute", SimpleImputer(strategy="constant", fill_value="yok")),
                                 ("encode", encoder)]),
          make_column_selector(dtype_include="object"))],
        verbose_feature_names_out=False).set_output(transform="pandas")
    pipe = Pipeline([
        ("features", FeatureBuilder(amenities=feature_engineering, distances=feature_engineering)),
        ("rare", RareCategoryGrouper(min_count=10 if rare_grouping else 0)),
        ("winsor", Winsorizer(enabled=winsorize)),
        ("redundant", RedundantDropper(enabled=drop_redundant)),
        ("columns", columns),
        ("names", SafeNames()),
        ("model", model),
    ])
    target = TransformedTargetRegressor(
        regressor=pipe, func=np.log if log_target else _identity,
        inverse_func=np.exp if log_target else _identity, check_inverse=False)
    return TargetTrimmer(regressor=target, trim=trim_target)
