"""Adım 3: Veri kalitesi soruları (VK02-VK16) veriyle cevaplanır.

Analiz eğitim kümesinde yapılır. İstisnalar: VK02 fiyatı boş ilanları (iki
kümede de yok) eğitimle karşılaştırır; VK13 test kümesinin yalnızca özetine
bakar ve hiçbir model kararı için kullanılmaz. Bulguların sayısal cümleleri
tables/vk_bulgular.csv dosyasına yazılır.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandera.pandas as pa  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, TABLES, TARGET  # noqa: E402
from src.data import basic_clean, load_raw  # noqa: E402
from src.schema import feature_columns, validity_schema  # noqa: E402

from src.plot import save  # noqa: E402
from src.fmt import dec, num, pct  # noqa: E402

train = pd.read_pickle(PROCESSED / "train.pkl")
test = pd.read_pickle(PROCESSED / "test.pkl")
raw = load_raw()
clean = basic_clean(raw)
answers = {}  # id -> bulgu cümlesi

# VK02: Fiyatı boş ilanlar neden boş?
missing_all = clean[clean["price"].isna()]
missing = missing_all[missing_all["minimum_nights"] < 28]  # eğitimle aynı kapsam
cmp = pd.DataFrame({
    "fiyatı boş (kısa süreli)": [missing["availability_30"].eq(0).mean(),
                   missing["availability_365"].eq(0).mean(),
                   missing["number_of_reviews_ltm"].eq(0).mean(),
                   missing["minimum_nights"].ge(28).mean(),
                   missing["room_type"].eq("Entire home/apt").mean()],
    "eğitim": [train["availability_30"].eq(0).mean(),
               train["availability_365"].eq(0).mean(),
               train["number_of_reviews_ltm"].eq(0).mean(),
               train["minimum_nights"].ge(28).mean(),
               train["room_type"].eq("Entire home/apt").mean()],
}, index=["sonraki 30 gün hiç müsait değil", "365 gün boyunca hiç müsait değil", "son 12 ayda yorum yok",
          "minimum_nights >= 28", "tüm ev/daire"])
cmp.to_csv(TABLES / "vk02_fiyati_bos.csv", encoding="utf-8-sig")
a30, a365 = cmp.loc["sonraki 30 gün hiç müsait değil"], cmp.loc["365 gün boyunca hiç müsait değil"]
col = "fiyatı boş (kısa süreli)"
answers["VK02"] = (
                   f"Fiyatı boş {num(len(missing_all))} ilanın {num(len(missing_all) - len(missing))} "
                   f"tanesi uzun süreli (minimum_nights >= 28), kapsam dışı. Kalan {num(len(missing))} "
                   f"kısa süreli ilanda sonraki 30 gün hiç müsait olmayanların oranı "
                   f"{pct(a30[col])}, eğitimde {pct(a30['eğitim'])}; bütün yıl kapalı olanların oranı "
                   f"{pct(a365[col])}, eğitimde {pct(a365['eğitim'])}. Boşluk gözlenen müsaitlikle "
                   "güçlü biçimde ilişkili, yani tamamen rastgele değil (MCAR değil). MAR mı MNAR mı "
                   "olduğu gözlenen veriden ayırt edilemez. Yorum: fiyat yakın tarih için alınan "
                   "teklif; müsait gecesi olmayan ilana teklif çıkmıyor. Bu ilanlar modelin kapsamı "
                   "dışında.")

# VK03: Yorum puanlarındaki boşluk yapısal mı?
no_reviews = train["number_of_reviews"].eq(0)
review_cols = [c for c in train.columns if c.startswith("review_scores_")] + [
    "reviews_per_month", "days_since_first_review", "days_since_last_review"]
mismatch = {c: int((train[c].isna() != no_reviews).sum()) for c in review_cols}
all_structural = all(v == 0 for v in mismatch.values())
answers["VK03"] = (
                   (f"Yapısal: yorumla ilgili {len(review_cols)} sütunun her biri tam olarak hiç yorumu "
                    f"olmayan {num(no_reviews.sum())} ilanda boş (sütun sütun kontrol edildi, istisna "
                    "yok). Boşluk 'henüz yorum yok' bilgisi taşıyor; ortalama ile doldurmak bu bilgiyi "
                    "siler." if all_structural else
                    "Boşluk yalnızca kısmen yapısal; 'yorum yok' satırlarıyla örtüşmeyen sütunlar: "
                    + ", ".join(f"{c} ({v} satır)" for c, v in mismatch.items() if v)))

# VK04 ve VK07: Geçerlilik ve tutarlılık kuralları (pandera)
try:
    validity_schema().validate(train, lazy=True)
    fails = pd.DataFrame(columns=["kural", "satir"])
except pa.errors.SchemaErrors as err:
    fc = err.failure_cases
    fc["kural"] = np.where(fc["schema_context"] == "DataFrameSchema", fc["check"],
                           fc["column"].astype(str) + ": " + fc["check"].astype(str))
    fails = fc.groupby("kural")["index"].nunique().rename("satir").reset_index()
fails = fails.sort_values("satir", ascending=False)
fails.to_csv(TABLES / "vk04_vk07_kural_ihlalleri.csv", index=False, encoding="utf-8-sig")
host_rule = "ev sahibi ilan sayısı = tür bazında toplam"
col_rules = fails[~fails["kural"].eq(host_rule) & fails["kural"].str.contains(":")]
range_rows = int(col_rules["satir"].sum()) if len(col_rules) else 0
answers["VK04"] = (
                   ("Aralık kuralı ihlali yok" if range_rows == 0 else
                    f"Aralık kuralı ihlali {range_rows} satırda (eğitimin "
                    f"%{dec(100 * range_rows / len(train))}): ") + (
                       ", ".join(f"{r.kural} ({r.satir} satır)" for r in col_rules.itertuples())
                       or "") + ".")
# Tür bazındaki alt sayılarda otel odası yok mu?
hotel_per_host = raw[raw["room_type"].eq("Hotel room")].groupby("host_id").size()
gap = (train["calculated_host_listings_count"]
       - train["calculated_host_listings_count_entire_homes"]
       - train["calculated_host_listings_count_private_rooms"]
       - train["calculated_host_listings_count_shared_rooms"])
gap_rows = gap.ne(0)
explained = (gap[gap_rows] == train.loc[gap_rows, "host_id"].map(hotel_per_host).fillna(0)).mean()
n_host_rule = int(fails.loc[fails["kural"].eq(host_rule), "satir"].sum())
# Liste fiyatı gösterilen fiyattan düşükse: teklife eklenen vergi ya da ücret kalemleri
above = train[train["liste_fiyati"] < 0.99 * train["price"]]
fee_items = raw.set_index("id").loc[above["id"], "price_quote_raw"].map(
    lambda s: {i.get("description", "") for i in json.loads(s)["quote"].get("raw_price_line_items") or []})
n_tax = int(fee_items.map(lambda d: "Taxes" in d).sum())
n_resort = int(fee_items.map(lambda d: "Resort fee" in d and "Taxes" not in d).sum())
other_frame = fails[~fails["kural"].str.contains(":") & ~fails["kural"].eq(host_rule)]
# reviews_per_month: sözlükteki formül (ay = 365/12 gün) ile ay = 30 gün karşılaştırması
rv = raw.set_index("id").loc[train["id"]]
rv = rv[rv["reviews_per_month"].notna()]
days = (pd.to_datetime(rv["last_scraped"]) - pd.to_datetime(rv["first_review"])).dt.days


def rpm_match(month_days):
    expected = np.where(days <= 30, rv["number_of_reviews"],
                        rv["number_of_reviews"] / ((days + 1) / month_days))
    return float((np.abs(rv["reviews_per_month"] - np.round(expected, 2)) <= 0.011).mean())


match_dict, match_30 = rpm_match(365 / 12), rpm_match(30)
answers["VK07"] = (
                   f"Ev sahibi ilan sayısı {n_host_rule} satırda alt sayıların toplamını tutmuyor; "
                   f"bu satırlarda fark, ev sahibinin otel odası ilanı sayısına eşit (oran "
                   f"{pct(explained)}; alt sayılarda otel odası türü yok). Diğer tutarlılık kuralları: "
                   + (", ".join(f"{r.kural} ({r.satir})" for r in other_frame.itertuples())
                      or "ihlal yok") + "."
                   + (f" Liste fiyatı gösterilen fiyattan düşük olan {len(above)} satırın {n_tax} "
                      f"tanesinde teklife vergi, {n_resort} tanesinde resort fee eklenmiş; liste "
                      f"fiyatı ikisini de içermez." if len(above) else "")
                   + f" reviews_per_month, toplama tarihiyle hesaplanınca sözlükteki formüle (ay = "
                   f"365/12 gün) satırların {pct(match_dict)} kadarında, ay = 30 gün alınırsa "
                   f"{pct(match_30)} kadarında uyuyor"
                   + ("; veri tutarlı, sözlükteki formül açıklaması hatalı." if match_30 > 0.99 and
                      match_dict < 0.9 else "."))

# VK05: Uç fiyatlar
log_p = np.log(train[TARGET])
q1, q3 = train[TARGET].quantile([0.25, 0.75])
raw_fence = q3 + 1.5 * (q3 - q1)
lq1, lq3 = log_p.quantile([0.25, 0.75])
log_hi, log_lo = np.exp(lq3 + 1.5 * (lq3 - lq1)), np.exp(lq1 - 1.5 * (lq3 - lq1))
group_median = train.groupby(["room_type", "accommodates"])[TARGET].transform("median")
train_rel = train.assign(goreli_fiyat=train[TARGET] / group_median)
top = train_rel.nlargest(15, TARGET)[[TARGET, "goreli_fiyat", "room_type", "property_type",
                                      "accommodates", "bedrooms", "neighbourhood_cleansed",
                                      "number_of_reviews", "availability_365"]]
top.to_csv(TABLES / "vk05_en_pahali_15.csv", index=False, encoding="utf-8-sig")
extreme = train_rel["goreli_fiyat"] >= 10
extreme_rel = int(extreme.sum())
never_booked = lambda d: d["number_of_reviews"].eq(0) & d["availability_365"].gt(300)  # noqa: E731
answers["VK05"] = (
                   f"IQR üst sınırını ({num(raw_fence)} TL) aşan fiyat oranı ham ölçekte "
                   f"{pct((train[TARGET] > raw_fence).mean())}; log ölçekte IQR dışı oran "
                   f"{pct(((train[TARGET] > log_hi) | (train[TARGET] < log_lo)).mean())}. "
                   f"{extreme_rel} ilan aynı oda tipi ve kişi sayısındaki ilanların medyanının en az "
                   f"10 katı. Bunların {num(never_booked(train_rel[extreme]).sum())} tanesinde "
                   f"(oran {pct(never_booked(train_rel[extreme]).mean())}) 'hiç yorum yok ve yılın 300+ "
                   f"günü müsait' deseni var; tüm eğitimde bu desenin oranı "
                   f"{pct(never_booked(train_rel).mean())}"
                   + (". Bu aşırı ilanların bir "
                      "kısmı kiralanmayan ilanda 'yer tutucu' fiyat desenine uyuyor, tamamı değil."
                      if never_booked(train_rel[extreme]).mean() > 2 * never_booked(train_rel).mean()
                      else ". Aşırı ilanlar yer tutucu desenine belirgin biçimde daha sık uymuyor.")
                   + " Ön işlemede hedef kırpma ablasyonla sınanacak.")

# VK06: Kopyalar ve çelişen hedef
feat = (feature_columns("sayisal") + feature_columns("kategorik") + feature_columns("ikili"))
key = train[feat].astype(str).agg("|".join, axis=1) + "|" + train["amenities_list"].map(str)
same_features = key.duplicated(keep=False)
prices_per_key = train.groupby(key)[TARGET].agg(["nunique", "min", "max", "size"])
conflict = prices_per_key[(prices_per_key["size"] > 1) & (prices_per_key["nunique"] > 1)]
rows_in_conflict = conflict["size"].sum()
answers["VK06"] = (
                   f"Tüm özellikleri başka bir ilanla aynı olan ilan oranı {pct(same_features.mean())}. "
                   f"Bunlardan {num(rows_in_conflict)} ilan aynı özelliklere "
                   f"farklı fiyat verilmiş gruplarda ({len(conflict)} grup; grup içi en yüksek/en "
                   f"düşük fiyat oranının medyanı {dec((conflict['max'] / conflict['min']).median())}). "
                   f"Bu, aynı özelliklerden tahminin ulaşabileceği alt hata sınırını gösterir.")

# VK08: Güncellik
answers["VK08"] = (
                   f"Eğitimde hiç yorum almamış ilan oranı {pct(train['number_of_reviews'].eq(0).mean())}, "
                   f"son 12 ayda yorum almamış olanların oranı "
                   f"{pct(train['number_of_reviews_ltm'].eq(0).mean())}, son yorumu 3 yıldan eski olanların "
                   f"oranı {pct(train['days_since_last_review'].gt(3 * 365).mean())}. Fiyat 25 Eylül 2026 "
                   f"tarihli teklif; pasif görünen ilanlar da güncel fiyat taşıyor.")

# VK09: Aynı değerin farklı yazımı
text_report = []
for c in ["property_type", "room_type", "neighbourhood_cleansed", "license_type"]:
    values = train[c].dropna().astype(str)
    normalized = values.str.strip().str.lower().str.replace(r"\s+", " ", regex=True)
    counts = values.value_counts()
    text_report.append((c, values.nunique(), normalized.nunique(), int((counts < 10).sum()),
                        counts[counts < 10].sum() / len(values)))
text_df = pd.DataFrame(text_report, columns=["sutun", "farkli_deger", "normalize_sonrasi",
                                             "10dan_az_deger", "nadir_satir_payi"])
text_df.to_csv(TABLES / "vk09_kategoriler.csv", index=False, encoding="utf-8-sig")
pt = text_df.set_index("sutun").loc["property_type"]
same_spelling = (text_df["farkli_deger"] == text_df["normalize_sonrasi"]).all()
raw_license = raw.set_index("id").loc[train["id"], "license"].dropna().astype(str)
license_forms = raw_license.str.replace(r"\d", "9", regex=True).value_counts()
from sklearn.model_selection import GroupKFold  # noqa: E402
unseen_rows = 0
for fit_idx, val_idx in GroupKFold(n_splits=5).split(train, groups=train["host_id"]):
    fit, val = train.iloc[fit_idx], train.iloc[val_idx]
    unseen_rows += sum((~val[c].isin(set(fit[c]))).sum()
                       for c in ["property_type", "neighbourhood_cleansed", "room_type", "license_type"])
answers["VK09"] = (
                   ("Yazım farkı yok: büyük/küçük harf ve boşluk düzeltmesi farklı değer sayısını "
                    "değiştirmiyor. " if same_spelling else
                    "Yazım farkı var: normalleştirme farklı değer sayısını azaltıyor. ")
                   + "property_type: " f"{int(pt['farkli_deger'])} farklı değer, bunlardan "
                   f"{int(pt['10dan_az_deger'])} tanesi 10'dan az satırda (satır payı "
                   f"{pct(pt['nadir_satir_payi'])}); bunlar ön işlemede gruplanmalı. Eğitimin içinde "
                   f"ev sahibi bazında 5 katlı bölmede, doğrulama katlarında eğitim katında görülmemiş "
                   f"kategorili {unseen_rows} satır çıkıyor; kodlama bilinmeyen kategoriyi hata vermeden "
                   f"karşılamalı. Ham license değerlerinin rakamlar maskelenince {len(license_forms)} "
                   f"farklı biçimi var (en sık: " + ", ".join(f"{k} ({v})" for k, v in license_forms.head(3).items())
                   + ").")

# VK13: Eğitim ve test özet karşılaştırması (yalnızca özet)
new_cats = {c: sorted(set(test[c].dropna()) - set(train[c].dropna()))
            for c in ["property_type", "room_type", "neighbourhood_cleansed", "license_type"]}
n_new_rows = sum(test[c].isin(v).sum() for c, v in new_cats.items())
answers["VK13"] = (
                   f"Testte eğitimde olmayan kategori: "
                   + ", ".join(f"{c} {len(v)}" for c, v in new_cats.items() if v)
                   + f" (toplam {n_new_rows} satır). Log fiyat medyanı eğitim "
                   f"{dec(log_p.median())}, test {dec(np.log(test[TARGET]).median())}. "
                   "Yalnızca betimleme; hiçbir model kararı bu karşılaştırmaya dayanmıyor.")

# VK16: Hedefte indirim
quote = raw.set_index("id").loc[train["id"], "price_quote_raw"].map(lambda s: json.loads(s)["quote"])
discount = quote.map(lambda q: float(q.get("discount_amount") or 0))
subtotal = pd.to_numeric(quote.map(lambda q: q.get("nightly_subtotal")), errors="coerce")
kinds = quote.map(lambda q: "; ".join(sorted({i.get("description", "") for i in
                                              (q.get("raw_price_line_items") or [])
                                              if i.get("item_type") == "discount_amount"})))
has_discount = discount.gt(0)
rate = (discount / subtotal)[has_discount]
kinds[has_discount].value_counts().rename("ilan").to_csv(TABLES / "vk16_indirim_turleri.csv",
                                                          encoding="utf-8-sig")
answers["VK16"] = (
                   f"Eğitimde indirimli fiyat oranı {pct(has_discount.mean())}; indirim oranının "
                   f"medyanı {pct(rate.median())} (çeyrekler {pct(rate.quantile(.25))}-"
                   f"{pct(rate.quantile(.75))}). En sık: "
                   + ", ".join(f"{k} ({v})" for k, v in kinds[has_discount].value_counts().head(2).items())
                   + ". Karar: hedef indirim öncesi liste fiyatı (liste_fiyati).")

# Şekiller
INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})

miss = train[feat + ["amenities_list"]].isna().mean()
miss = miss[miss > 0].sort_values()
fig, ax = plt.subplots(figsize=(6.3, 0.26 * len(miss) + 0.9))
ax.barh(miss.index, 100 * miss.values, height=0.7, color=BLUE, edgecolor="white", linewidth=1)
ax.set_xlabel("Eğitim kümesinde eksik oranı (%)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
review_like = miss[miss > 0.1].index
same_rows = all(train[c].isna().eq(train["number_of_reviews"].eq(0)).all() for c in review_like)
ax.set_title("Eksik değer içeren özellikler", loc="left", color=INK, fontsize=10, fontweight="bold",
             pad=18)
if same_rows:
    ax.text(0, 1.01, f"Yorumla ilgili {len(review_like)} sütunun boşluğu aynı satırlarda: hiç yorumu "
            f"olmayan ilanlar ({pct(train['number_of_reviews'].eq(0).mean())})",
            transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
save(fig, FIGURES / "sekil_eksik_degerler.png")
plt.close(fig)

fig, ax = plt.subplots(figsize=(6.3, 3.0))
bins = np.logspace(np.log10(train[TARGET].min()), np.log10(train[TARGET].max()), 60)
counts, _, _ = ax.hist(train[TARGET], bins=bins, color=BLUE, edgecolor="white", linewidth=0.6)
ax.set_ylim(0, counts.max() * 1.3)
ax.set_xscale("log")
ax.set_xticks([300, 1000, 3000, 10000, 30000, 100000, 300000])
ax.set_xticklabels(["300", "1 bin", "3 bin", "10 bin", "30 bin", "100 bin", "300 bin"])
for x, label, side in [(raw_fence, "IQR üst sınırı\n(ham ölçek)", "right"),
                       (log_hi, "IQR üst sınırı\n(log ölçek)", "left")]:
    ax.axvline(x, color=INK, lw=1, ls="--")
    ax.text(x / 1.08 if side == "right" else x * 1.08, ax.get_ylim()[1] * 0.99, label,
            fontsize=7.5, color=INK, va="top", ha=side)
ax.set_xlabel("Gecelik fiyat (TL, log ölçek)")
ax.set_ylabel("İlan sayısı")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_title("Eğitim kümesinde gecelik fiyat dağılımı", loc="left", color=INK, fontsize=10,
             fontweight="bold")
save(fig, FIGURES / "sekil_fiyat_dagilimi.png")
plt.close(fig)

# Bulgu cümleleri
pd.DataFrame(list(answers.items()), columns=["id", "bulgu"]).to_csv(
    TABLES / "vk_bulgular.csv", index=False, encoding="utf-8-sig")
for vid, result in answers.items():
    print(f"{vid}: {result}\n")
print(fails.to_string(index=False))
print(top.to_string(index=False))
