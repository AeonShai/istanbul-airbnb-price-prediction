"""Değerlendirme düzeni: sabit katlar, metrikler ve deney özetleri.

Bütün karşılaştırmalar aynı 5 katlı, ev sahibi bazlı GroupKFold katlarında
yapılır; böylece iki modelin farkı kat kat eşleştirilerek ölçülebilir.
"""
from __future__ import annotations

import time

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import make_scorer
from sklearn.model_selection import GroupKFold

from .config import CV_FOLDS, GROUP, TARGET

MIN_PRICE = 1.0  # TL; log almak için tahmin alt sınırı


def cv_folds(train: pd.DataFrame) -> list[tuple[np.ndarray, np.ndarray]]:
    return list(GroupKFold(n_splits=CV_FOLDS).split(train, groups=train[GROUP]))


def _log_pred(pred) -> np.ndarray:
    return np.log(np.clip(np.asarray(pred, dtype=float), MIN_PRICE, None))


def rmse_log(y_true, y_pred) -> float:
    return float(np.sqrt(np.mean((np.log(np.asarray(y_true, dtype=float)) - _log_pred(y_pred)) ** 2)))


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.clip(np.asarray(y_pred, dtype=float), MIN_PRICE, None)
    ly, lp = np.log(y_true), np.log(y_pred)
    return {
        "rmse_log": float(np.sqrt(np.mean((ly - lp) ** 2))),
        "mae_tl": float(np.mean(np.abs(y_true - y_pred))),
        "mdape": float(np.median(np.abs(y_pred - y_true) / y_true)),
        "r2_log": float(1 - np.sum((ly - lp) ** 2) / np.sum((ly - ly.mean()) ** 2)),
    }


neg_rmse_log = make_scorer(lambda y, p: -rmse_log(y, p))


def cross_validate(estimator, train: pd.DataFrame, folds, return_predictions: bool = False):
    """Her kat için doğrulama ve eğitim metrikleri; satırlar katlar.

    Eğitim metriği modelin gerçekten eğitildiği satırlarda ölçülür: hedef kırpma
    açıksa kırpılan satırlar hariç. Doğrulama her zaman bütün satırlarda.
    return_predictions: ayrıca her satırın kendi doğrulama katındaki tahmini (TL) döner.
    """
    y = train[TARGET].to_numpy()
    rows = []
    oof = np.full(len(train), np.nan)
    for k, (fit_idx, val_idx) in enumerate(folds):
        start = time.perf_counter()
        model = clone(estimator).fit(train.iloc[fit_idx], y[fit_idx])
        seconds = time.perf_counter() - start
        oof[val_idx] = model.predict(train.iloc[val_idx])
        val = metrics(y[val_idx], oof[val_idx])
        used = fit_idx[model.keep_] if hasattr(model, "keep_") else fit_idx
        fit = metrics(y[used], model.predict(train.iloc[used]))
        rows.append({"kat": k, **val, **{f"egitim_{m}": v for m, v in fit.items()},
                     "sure_sn": seconds})
    frame = pd.DataFrame(rows)
    return (frame, oof) if return_predictions else frame


def paired_difference(a: pd.DataFrame, b: pd.DataFrame, metric: str = "rmse_log") -> tuple[float, float]:
    """b - a farkının kat ortalaması ve standart hatası (aynı katlar)."""
    d = b[metric].to_numpy() - a[metric].to_numpy()
    return float(d.mean()), float(d.std(ddof=1) / np.sqrt(len(d)))


def summarize(name: str, model: str, folds: pd.DataFrame) -> dict:
    """Bir deneyin kat sonuçlarını tek satırlık özete çevirir."""
    return {
        "deney": name,
        "model": model,
        "rmse_log": round(folds["rmse_log"].mean(), 5),
        "rmse_log_ss": round(folds["rmse_log"].std(ddof=1), 5),
        "mae_tl": round(folds["mae_tl"].mean(), 1),
        "mdape": round(folds["mdape"].mean(), 5),
        "r2_log": round(folds["r2_log"].mean(), 5),
        "egitim_rmse_log": round(folds["egitim_rmse_log"].mean(), 5),
        "egitim_tanimi": "egitilen_satirlar",
        "sure_sn": round(folds["sure_sn"].mean(), 2),
    }


def learning_curve(estimator, train: pd.DataFrame, folds, fractions, seed: int = 42) -> pd.DataFrame:
    """Her katın eğitim kısmının belirli oranlarıyla eğitip eğitim ve doğrulama hatasını ölçer.

    Alt örnek her kat ve oran için sabit tohumla rastgele seçilir; doğrulama kısmı hep tamdır.
    Eğitim hatası, modelin gerçekten eğitildiği satırlarda (kırpılanlar hariç) ölçülür.
    """
    y = train[TARGET].to_numpy()
    rng = np.random.default_rng(seed)
    rows = []
    for k, (fit_idx, val_idx) in enumerate(folds):
        order = rng.permutation(fit_idx)
        for frac in fractions:
            sub = np.sort(order[: max(1, int(round(frac * len(fit_idx))))])
            model = clone(estimator).fit(train.iloc[sub], y[sub])
            used = sub[model.keep_] if hasattr(model, "keep_") else sub
            rows.append({"kat": k, "oran": frac, "n_egitim": len(sub),
                         "egitim_rmse_log": rmse_log(y[used], model.predict(train.iloc[used])),
                         "dogrulama_rmse_log": rmse_log(y[val_idx], model.predict(train.iloc[val_idx]))})
    return pd.DataFrame(rows)
