"""Adım 1: Ham veriyi oku, hedefi olmayan satırları çıkar, eğitim/test ayır.

Test kümesi burada bir kez ayrılır ve son değerlendirmeye kadar kullanılmaz.
Ayırma ev sahibi (host_id) bazında yapılır; gerekçesi aşağıda basılan sayılar.
Çıktılar: data/split_ids.csv, tables/v01_bolme.csv (bölme özeti),
tables/tablo_veri_seti_sartlar.csv (veri seti özeti), tables/tablo_degiskenler.csv (değişkenler).
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import GROUP, PROCESSED, ROOT, TABLES, TARGET  # noqa: E402
from src.data import (apply_scope, basic_clean, drop_missing_quote,  # noqa: E402
                      load_raw, split_train_test)
from src.fmt import num, pct  # noqa: E402
from src.schema import feature_columns, registry  # noqa: E402

raw = load_raw()
print(f"Ham veri: {raw.shape[0]:,} satır, {raw.shape[1]} sütun")
clean = basic_clean(raw)
priced = drop_missing_quote(clean)
print(f"Fiyatı boş olan {len(clean) - len(priced):,} ilan çıkarıldı -> {len(priced):,} satır")
df = apply_scope(priced)
assert df[TARGET].notna().all(), "kapsamdaki her ilanın liste fiyatı olmalı"
print(f"Aylık fiyatlı {len(priced) - len(df):,} ilan kapsam dışı -> {len(df):,} satır")

per_host = df.groupby(GROUP).size()
print(f"Ev sahibi sayısı: {per_host.size:,}")
print(f"En büyük 10 ev sahibinin ilan payı: {per_host.nlargest(10).sum() / len(df):.1%}")
print(f"10+ ilanı olan ev sahiplerinin ilan payı: {(df[GROUP].map(per_host) >= 10).mean():.1%}")
dup_cols = [GROUP, "room_type", "accommodates", "bedrooms", "beds",
            "neighbourhood_cleansed", TARGET]
print(f"Aynı ev sahibi + aynı özellikler + aynı fiyat tekrar oranı: "
      f"{df.duplicated(subset=dup_cols, keep=False).mean():.1%}")

train, test = split_train_test(df)
print(f"Eğitim: {len(train):,} satır ({len(train) / len(df):.1%}), "
      f"Test: {len(test):,} satır ({len(test) / len(df):.1%})")
print(f"Medyan fiyat -> eğitim {train[TARGET].median():,.0f} TL, "
      f"test {test[TARGET].median():,.0f} TL")

train.to_pickle(PROCESSED / "train.pkl")
test.to_pickle(PROCESSED / "test.pkl")
pd.concat([train[["id"]].assign(kume="egitim"), test[["id"]].assign(kume="test")]) \
  .to_csv(ROOT / "data" / "split_ids.csv", index=False)

# Bölme özeti: ham döküm, kapsam ve kümelerdeki ilan ve ev sahibi sayıları.
pd.DataFrame([("ham döküm satır", raw.shape[0]), ("ham döküm sütun", raw.shape[1]),
              ("fiyatı olan ilan", len(priced)),
              ("kapsamdaki ilan (fiyatı olan, kısa süreli)", len(df)),
              ("eğitim ilan", len(train)), ("eğitim ev sahibi", train[GROUP].nunique()),
              ("test ilan", len(test)), ("test ev sahibi", test[GROUP].nunique())],
             columns=["olcu", "deger"]).to_csv(TABLES / "v01_bolme.csv", index=False, encoding="utf-8-sig")

# Veri seti özeti: boyut, özellik türleri, eksik ve aykırı değerler.
# Satır sayısı tüm kapsamdan; dağılım istatistikleri yalnızca eğitim kümesinden.
num_cols = feature_columns("sayisal")
cat_cols = feature_columns("kategorik") + feature_columns("ikili")
miss = train[num_cols + cat_cols].isna().mean().sort_values(ascending=False)
q1, q3 = train[TARGET].quantile([0.25, 0.75])
iqr_out = ((train[TARGET] < q1 - 1.5 * (q3 - q1)) | (train[TARGET] > q3 + 1.5 * (q3 - q1))).mean()
rows = [
    ("En az 5.000 satır", f"{num(len(df))} satır (fiyatı olan, kısa süreli konaklama ilanları)"),
    ("En az 10 özellik", f"{len(num_cols) + len(cat_cols)} aday özellik"),
    ("Sayısal + kategorik", f"{len(num_cols)} sayısal, {len(cat_cols)} kategorik/ikili"),
    ("Hedef değişken", "liste_fiyati: kısa süreli konaklamada indirim öncesi gecelik fiyat (TL), regresyon"),
    ("Eksik değer (eğitim)", f"{(miss > 0).sum()} özellikte eksik; en yüksek: "
                    + ", ".join(f"{k} {pct(v)}" for k, v in miss.head(3).items())),
    ("Aykırı değer (eğitim)", f"IQR sınırları dışındaki fiyat oranı {pct(iqr_out)}; "
                              f"medyan {num(train[TARGET].median())} TL, en yüksek {num(train[TARGET].max())} TL"),
    ("Kaynak", "Inside Airbnb, İstanbul, 25 Eylül 2026 (CC BY 4.0)"),
]
table = pd.DataFrame(rows, columns=["Şart", "Bu veri setinde"])
table.to_csv(TABLES / "tablo_veri_seti_sartlar.csv", index=False, encoding="utf-8-sig")
print(table.to_string(index=False))

# Değişkenler tablosu: sütun kaydı + veri sözlüğündeki açıklama + eğitim kümesindeki eksik oranı
dictionary = pd.read_csv(ROOT / "data" / "raw" / "inside_airbnb_data_dictionary_v4.3.csv",
                         skiprows=7)
dictionary = (dictionary[dictionary["Field"].notna()]
              .drop_duplicates("Field").set_index("Field"))  # ilk bölüm listings.csv
variables = registry().copy()
variables["sozlukte_var"] = variables["sutun"].isin(dictionary.index)
variables["sozluk_aciklamasi"] = variables["sutun"].map(dictionary["Description"]).fillna("")
missing = train.isna().mean()
variables["egitimde_eksik_yuzde"] = variables["sutun"].map(lambda c: round(100 * missing[c], 1)
                                                           if c in missing else "")
variables.to_csv(TABLES / "tablo_degiskenler.csv", index=False, encoding="utf-8-sig")
