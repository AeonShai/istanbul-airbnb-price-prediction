"""Ham veriyi okuma, satır bazında dönüşümler ve eğitim/test bölmesi.

basic_clean hiçbir istatistik öğrenmez (metni sayıya çevirir, tarihten gün
sayısı çıkarır), bu yüzden bölmeden önce uygulanması sızıntıya yol açmaz.
Doldurma, ölçekleme, aykırı değer gibi veriden öğrenen adımlar yalnızca eğitim
verisiyle öğrenilir. Hangi sütunun tutulacağına src/sutunlar.tsv karar verir.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

from .config import GROUP, RANDOM_STATE, RAW_FILE, SNAPSHOT_DATE, TEST_SIZE
from .schema import KEPT_ROLES, columns


def load_raw() -> pd.DataFrame:
    return pd.read_csv(RAW_FILE, low_memory=False)


def _money(s: pd.Series) -> pd.Series:
    return pd.to_numeric(
        s.astype("string").str.replace(r"[$,]", "", regex=True), errors="coerce"
    )


def _bool(s: pd.Series) -> pd.Series:
    return s.map({"t": 1.0, "f": 0.0})


def _days_before_snapshot(s: pd.Series) -> pd.Series:
    snap = pd.Timestamp(SNAPSHOT_DATE)
    return (snap - pd.to_datetime(s, errors="coerce")).dt.days.astype(float)


def _parse_bathrooms(text: pd.Series) -> tuple[pd.Series, pd.Series]:
    t = text.astype("string").str.lower()
    num = pd.to_numeric(t.str.extract(r"(\d+(?:\.\d+)?)")[0], errors="coerce")
    num = num.where(~(num.isna() & t.str.contains("half", na=False)), 0.5)
    shared = t.str.contains("shared", na=False).astype(float)
    shared[t.isna()] = np.nan
    return num.astype(float), shared


def _parse_amenities(s: pd.Series) -> pd.Series:
    def parse(x):
        if not isinstance(x, str):
            return []
        try:
            return [a.strip().lower() for a in json.loads(x)]
        except (ValueError, TypeError):
            return []
    return s.map(parse)


def _quote_fields(raw_quote: pd.Series) -> pd.DataFrame:
    """Fiyat teklifinden aylık işaretini, indirim öncesi toplamı ve indirimi okur."""
    def number(v):
        return np.nan if v is None else float(v)

    def parse(x):
        if not isinstance(x, str):
            return (np.nan, np.nan, np.nan)
        q = json.loads(x).get("quote", {})
        return (number(q.get("is_monthly_priced")), number(q.get("nightly_subtotal")),
                number(q.get("discount_amount")))
    return pd.DataFrame(raw_quote.map(parse).tolist(), index=raw_quote.index,
                        columns=["aylik", "ara_toplam", "indirim"])


def basic_clean(raw: pd.DataFrame) -> pd.DataFrame:
    """Türetilen sütunları hesaplar ve kayıtta tutulan rollerdeki sütunları döndürür."""
    df = raw.copy()
    df["price"] = _money(df["price"])
    for c in columns(roles=KEPT_ROLES, kinds=["ikili"], derived=False):
        df[c] = _bool(df[c])
    df["host_tenure_months"] = (df["hosts_time_as_host_years"] * 12
                                + df["hosts_time_as_host_months"])
    df["user_tenure_months"] = (df["hosts_time_as_user_years"] * 12
                                + df["hosts_time_as_user_months"])
    df["days_since_first_review"] = _days_before_snapshot(df["first_review"])
    df["days_since_last_review"] = _days_before_snapshot(df["last_review"])
    df["bath_count"], df["bath_shared"] = _parse_bathrooms(df["bathrooms_text"])
    df["amenities_list"] = _parse_amenities(df["amenities"])
    lic = df["license"]
    df["license_type"] = np.select(
        [lic.isna().to_numpy(), (lic == "Exempt").to_numpy(),
         (lic == "Non-real estate listing").to_numpy()],
        ["yok", "muaf", "gayrimenkul_degil"], default="kayitli")
    df["teklif_gece"] = (pd.to_datetime(df["price_quote_checkout_date"])
                         - pd.to_datetime(df["price_quote_checkin_date"])).dt.days.astype(float)
    quote = _quote_fields(df["price_quote_raw"])
    df["teklif_aylik"] = quote["aylik"]
    # Hedef: indirim öncesi gecelik liste fiyatı. Gösterilen
    # fiyat (price) son dakika indirimi gibi teklif tarihine bağlı indirimleri içerir.
    df["liste_fiyati"] = quote["ara_toplam"] / df["teklif_gece"]
    df["indirim_orani"] = (quote["indirim"].fillna(0) / quote["ara_toplam"])
    return df[columns(roles=KEPT_ROLES)]


def drop_missing_quote(df: pd.DataFrame) -> pd.DataFrame:
    """Fiyat teklifi alınamamış (price boş) ilanları çıkarır."""
    return df[df["price"].notna()].reset_index(drop=True)


def apply_scope(df: pd.DataFrame) -> pd.DataFrame:
    """Kapsam: kısa süreli konaklama fiyatı. Aylık fiyatlandırılmış teklifler çıkarılır.

    Aylık teklif uzun konaklamanın (tekliflerin %91'i 100 gece) indirimli
    gecelik tutarıdır; kısa konaklama fiyatıyla aynı şeyi ölçmez. İşaret %99,8
    oranında minimum_nights >= 28 ile örtüşür.
    Kalan 45 ilanın minimum gecesi 28'den az ama teklifi aylık; hedefleri aylık
    fiyat olduğu için çıkarılır. Yeni bir ilan için kapsam minimum_nights < 28
    ile belirlenir; bu 45 ilan (%0,3) bu kuralla bilinemez, bilinen bir sınırdır.
    """
    return df[df["teklif_aylik"] == 0].reset_index(drop=True)


def split_train_test(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ev sahibi bazında bölme: bir ev sahibinin tüm ilanları aynı kümede."""
    gss = GroupShuffleSplit(n_splits=1, test_size=TEST_SIZE, random_state=RANDOM_STATE)
    train_idx, test_idx = next(gss.split(df, groups=df[GROUP]))
    return df.iloc[train_idx], df.iloc[test_idx]
