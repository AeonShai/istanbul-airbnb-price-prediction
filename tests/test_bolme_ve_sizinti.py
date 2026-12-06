"""Ev sahibi bazlı bölme ve veri sızıntısı kontrolleri.

- Eğitim/test bölmesi ve çapraz doğrulama katları ev sahibi bazında: bir ev sahibinin
  bütün ilanları aynı tarafta.
- Ön işleme yalnızca fit'e verilen veriden (çapraz doğrulamada katın eğitim kısmından) öğrenir.
- Hedefi içeren ya da hedeften hesaplanan sütunlar modele girmez.
"""
import re

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import Ridge

from src.config import CV_FOLDS, GROUP, PROCESSED, ROOT, TARGET
from src.data import apply_scope, basic_clean, drop_missing_quote, load_raw, split_train_test
from src.evaluate import cv_folds
from src.leakage import find_leaks
from src.preprocess import FeatureBuilder, RareCategoryGrouper, build_pipeline
from src.schema import columns, feature_columns, registry

# Test kümesini okumaya izinli betikler: bölme (yazar), VK13 (yalnızca özet), son değerlendirme
TEST_SET_ALLOWED = {"01_veri_ve_bolme.py", "03_veri_kalitesi.py", "07_test_degerlendirme.py"}


@pytest.fixture(scope="module")
def split():
    return split_train_test(apply_scope(drop_missing_quote(basic_clean(load_raw()))))


@pytest.fixture(scope="module")
def train():
    return pd.read_pickle(PROCESSED / "train.pkl")


# --- Ev sahibi bazlı bölme --------------------------------------------------------------


def test_egitim_ve_test_ev_sahipleri_ayrik(split):
    train, test = split
    assert set(train[GROUP]).isdisjoint(test[GROUP])


def test_bolme_kayitli_listeyle_ayni(split):
    train, test = split
    saved = pd.read_csv(ROOT / "data" / "split_ids.csv")
    assert set(saved.loc[saved.kume == "egitim", "id"]) == set(train["id"])
    assert set(saved.loc[saved.kume == "test", "id"]) == set(test["id"])


def test_katlar_ev_sahibi_bazinda_ve_tum_egitimi_bir_kez_kapsiyor(train):
    folds = cv_folds(train)
    assert len(folds) == CV_FOLDS
    seen = np.concatenate([val for _, val in folds])
    assert sorted(seen) == list(range(len(train)))
    for fit_idx, val_idx in folds:
        assert set(train[GROUP].iloc[fit_idx]).isdisjoint(train[GROUP].iloc[val_idx])


def test_katlar_her_calistirmada_ayni(train):
    a, b = cv_folds(train), cv_folds(train)
    assert all(np.array_equal(x[1], y[1]) for x, y in zip(a, b))


def test_test_kumesi_yalnizca_izinli_betiklerde_okunuyor():
    users = {p.name for p in (ROOT / "scripts").glob("*.py")
             if re.search(r"test\.pkl", p.read_text(encoding="utf-8"))}
    assert users <= TEST_SET_ALLOWED, users - TEST_SET_ALLOWED
    for p in (ROOT / "src").glob("*.py"):
        assert "test.pkl" not in p.read_text(encoding="utf-8"), p.name


# --- Ön işleme yalnızca eğitim katından öğrenir ------------------------------------------


def test_on_isleme_yalnizca_egitim_katindan_ogreniyor(train):
    """Katın eğitim kısmıyla kurulan hattın öğrendiği değerler yalnızca o satırlardan gelir."""
    fit_idx, _ = cv_folds(train)[0]
    fit = train.iloc[fit_idx]
    model = build_pipeline(Ridge()).fit(fit, fit[TARGET])
    used = fit.iloc[np.flatnonzero(model.keep_)]  # hedef kırpmadan sonra kalan eğitim satırları
    steps = model.regressor_.regressor_.named_steps
    assert steps["features"].amenities_ == FeatureBuilder().fit(used).amenities_
    numeric = FeatureBuilder().fit(used).transform(used).select_dtypes(include="number")
    for c, (lo, hi) in steps["winsor"].bounds_.items():
        assert np.isclose(lo, numeric[c].quantile(0.01), equal_nan=True), c
        assert np.isclose(hi, numeric[c].quantile(0.99), equal_nan=True), c
    # Aynı hat bütün eğitim kümesiyle kurulsaydı sınırlar farklı olurdu: öğrenilen değerler satıra bağlı.
    full = build_pipeline(Ridge()).fit(train, train[TARGET]).regressor_.regressor_.named_steps["winsor"]
    assert any(not np.isclose(full.bounds_[c][1], hi) for c, (_, hi) in steps["winsor"].bounds_.items()
               if c in full.bounds_)


def test_nadir_kategori_yalnizca_fit_verisinden_ogreniliyor():
    fit = pd.DataFrame({"tip": ["a"] * 12 + ["b"] * 3})
    new = pd.DataFrame({"tip": ["a", "b", "c"]})
    out = RareCategoryGrouper(min_count=10).fit(fit).transform(new)
    assert out["tip"].tolist() == ["a", "diger", "diger"]


# --- Sızıntı sütunları dışarıda --------------------------------------------------------


def test_sizinti_ve_hedef_sutunlari_modele_girmiyor(train):
    forbidden = set(columns(roles=["hedef", "sizinti", "grup", "anahtar", "baglam"]))
    built = FeatureBuilder().fit(train)
    assert not forbidden & set(built.base_columns_), forbidden & set(built.base_columns_)
    assert not forbidden & set(built.transform(train.head(50)).columns)


def test_hedeften_ya_da_sizintidan_turetilen_sutun_ozellik_olamaz():
    reg = registry().set_index("sutun")
    forbidden = set(columns(roles=["hedef", "sizinti"]))
    for col, row in reg[reg["kaynak"] != ""].iterrows():
        if forbidden & set(row["kaynak"].split(",")):
            assert row["rol"] != "ozellik", (col, row["kaynak"])


def test_detektor_bilinen_sizintilari_yakaliyor(split):
    """Sızıntı detektörünün kendisini sına: bilerek sızdırılmış sütunların hepsi yakalanmalı."""
    train, _ = split
    y = train[TARGET]
    fake = train.assign(
        log_y=np.log(y), shift_y=y + 500, sq_y=y ** 2, neg_y=-y,
        gelir=y * train["accommodates"], gece_fiyati=y / train["accommodates"],
        y_metin=y.round(-1).astype(str))
    numeric = ["log_y", "shift_y", "sq_y", "neg_y", "gelir", "accommodates"]
    found = find_leaks(fake, y, numeric, ["y_metin"])
    flagged = {item[1] for item in found}
    assert {"log_y", "shift_y", "sq_y", "neg_y", "gelir", "y_metin"} <= flagged, found
    assert "accommodates" not in {item[1] for item in found if item[0] == "tekdüze"}


def test_hicbir_ozellik_hedefi_ele_vermiyor(split):
    train, _ = split
    numeric = [c for c in feature_columns("sayisal") + feature_columns("ikili")
               if pd.api.types.is_numeric_dtype(train[c])]
    assert find_leaks(train, train[TARGET], numeric, feature_columns("kategorik")) == []


def test_turetilen_ozellikler_hedefi_ele_vermiyor(train):
    built = FeatureBuilder().fit(train).transform(train)
    numeric = built.select_dtypes(include="number").columns.tolist()
    categorical = built.select_dtypes(include="object").columns.tolist()
    assert find_leaks(built, train[TARGET], numeric, categorical) == []
