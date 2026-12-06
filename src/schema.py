"""Sütun kaydı (src/sutunlar.tsv): her sütunun varlığı, rolü ve türü.

Kod hangi sütunu tutacağını, atacağını ve modele vereceğini yalnızca bu kayıttan
okur. Bir sütunun rolünü değiştirmek için TSV dosyasındaki satırı değiştirin.
"""
from __future__ import annotations

from functools import lru_cache

import pandas as pd

from .config import ROOT

REGISTRY_FILE = ROOT / "src" / "sutunlar.tsv"

ROLES = {
    "anahtar": "satırı tanımlar, modele girmez",
    "hedef": "tahmin edilen değişken",
    "grup": "eğitim/test bölmesinin anahtarı, modele girmez",
    "ozellik": "modele girebilir",
    "baglam": "hedefin nasıl ölçüldüğünü anlatır, modele girmez",
    "metin": "serbest metin, şimdilik modele girmez",
    "kaynak": "yalnızca türetilen bir sütunu hesaplamak için okunur",
    "sizinti": "hedefi içerir ya da hedeften hesaplanır",
    "bos": "bu veri sürümünde boş ya da tek değerli",
    "kimlik": "URL, ad gibi bilgi taşımayan alanlar",
    "meta": "veri toplama bilgisi",
}
KINDS = {"sayisal", "kategorik", "ikili", "metin", "tarih", "liste", "kimlik"}
KEPT_ROLES = ("anahtar", "hedef", "grup", "ozellik", "baglam", "metin")


@lru_cache(maxsize=1)
def registry() -> pd.DataFrame:
    return pd.read_csv(REGISTRY_FILE, sep="\t", dtype=str, keep_default_na=False)


def columns(*, roles=None, kinds=None, derived=None) -> list[str]:
    reg = registry()
    mask = pd.Series(True, index=reg.index)
    if roles is not None:
        mask &= reg["rol"].isin(roles)
    if kinds is not None:
        mask &= reg["tur"].isin(kinds)
    if derived is not None:
        mask &= (reg["kaynak"] != "") == derived
    return reg.loc[mask, "sutun"].tolist()


def feature_columns(kind: str) -> list[str]:
    """Modele girebilecek özellikler, türüne göre (sayisal, kategorik, ikili, liste)."""
    return columns(roles=["ozellik"], kinds=[kind])


def validity_schema():
    """Değer aralığı ve tutarlılık kuralları (veri kalitesi: geçerlilik, tutarlılık).

    Kurallar veri sözlüğünden ve alan bilgisinden gelir; ihlaller hata değil
    bulgudur ve scripts/03_veri_kalitesi.py tarafından raporlanır.
    """
    import pandera.pandas as pa

    def ok_if_missing(*cols):
        return lambda d, rule: rule(d) | d[list(cols)].isna().any(axis=1)

    def frame_check(name, cols, rule):
        return pa.Check(lambda d: ok_if_missing(*cols)(d, rule), name=name)

    col = lambda *checks: pa.Column(checks=list(checks), nullable=True, required=True)  # noqa: E731
    in_range = pa.Check.in_range
    review_cols = columns(roles=["ozellik"], kinds=["sayisal"])
    review_cols = [c for c in review_cols if c.startswith("review_scores_")]
    cols = {c: col(in_range(0, 5)) for c in review_cols}
    cols.update({
        "price": col(pa.Check.gt(0)),
        "liste_fiyati": col(pa.Check.gt(0)),
        "latitude": col(in_range(40.7, 41.7)),      # İstanbul il sınırı, payla
        "longitude": col(in_range(27.8, 30.0)),
        "accommodates": col(in_range(1, 16)),       # Airbnb üst sınırı 16
        "bedrooms": col(in_range(0, 50)),
        "beds": col(in_range(0, 50)),
        "bath_count": col(in_range(0, 20)),
        "minimum_nights": col(pa.Check.ge(1)),
        "maximum_nights": col(pa.Check.ge(1)),
        "availability_30": col(in_range(0, 30)),
        "availability_60": col(in_range(0, 60)),
        "availability_90": col(in_range(0, 90)),
        "availability_365": col(in_range(0, 365)),
        "number_of_reviews": col(pa.Check.ge(0)),
        "reviews_per_month": col(pa.Check.ge(0)),
        "host_tenure_months": col(pa.Check.ge(0)),
    })
    checks = [
        frame_check("liste fiyatı >= gösterilen fiyat (%1 pay)", ["liste_fiyati", "price"],
                    lambda d: d.liste_fiyati >= 0.99 * d.price),
        frame_check("minimum_nights <= maximum_nights", ["minimum_nights", "maximum_nights"],
                    lambda d: d.minimum_nights <= d.maximum_nights),
        frame_check("son 12 ay yorum <= toplam yorum", ["number_of_reviews_ltm", "number_of_reviews"],
                    lambda d: d.number_of_reviews_ltm <= d.number_of_reviews),
        frame_check("son 30 gün yorum <= son 12 ay yorum",
                    ["number_of_reviews_l30d", "number_of_reviews_ltm"],
                    lambda d: d.number_of_reviews_l30d <= d.number_of_reviews_ltm),
        frame_check("müsaitlik 30 <= 60 <= 90 <= 365",
                    ["availability_30", "availability_60", "availability_90", "availability_365"],
                    lambda d: (d.availability_30 <= d.availability_60)
                    & (d.availability_60 <= d.availability_90)
                    & (d.availability_90 <= d.availability_365)),
        pa.Check(lambda d: ~((d.number_of_reviews == 0) & d.review_scores_rating.notna()),
                 name="yorum yokken puan yok"),
        frame_check("ilk yorum son yorumdan önce",
                    ["days_since_first_review", "days_since_last_review"],
                    lambda d: d.days_since_first_review >= d.days_since_last_review),
        frame_check("ev sahibi ilan sayısı = tür bazında toplam",
                    ["calculated_host_listings_count"],
                    lambda d: d.calculated_host_listings_count
                    == d.calculated_host_listings_count_entire_homes
                    + d.calculated_host_listings_count_private_rooms
                    + d.calculated_host_listings_count_shared_rooms),
    ]
    return pa.DataFrameSchema(cols, checks=checks)
