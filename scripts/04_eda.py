"""Adım 4: Keşifsel veri analizi (E01-E09), yalnızca eğitim kümesinde.

Bulgu cümlelerini bu betik hesaplar ve tables/e_bulgular.csv dosyasına yazar. Ayrıca
çarpıklık ve basıklık (e13), IQR ile Z-skoru aykırı sayıları (e14), kategorik
değişkenler arasında Cramér's V (e15), oda tipine göre kutu grafiği ve özellikler
arası korelasyon ısı haritası üretilir. "Göreli fiyat":
ilanın liste fiyatının, aynı oda tipi ve kişi kapasitesindeki ilanların medyan
fiyatına oranı; büyüklük ve oda tipinin etkisini ayıklamak için kullanılır.
"""
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, LogNorm  # noqa: E402
from scipy.stats import chi2_contingency  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, ROOT, TABLES, TARGET  # noqa: E402
from src.plot import save  # noqa: E402
from src.fmt import dec, num, pct  # noqa: E402
from src.schema import feature_columns  # noqa: E402

INK, INK2, GRID, AXIS, BLUE = "#191919", "#666666", "#e7e7e7", "#c2c2c2", "#257de0"
ORANGE = "#f47230"
BLUE_LIGHT = "#b6d5f8"
RAMP = ["#9dc8f7", "#84b9f3", "#6aabf1", "#519ced", "#338ced", "#257de0", "#2370cd",
        "#1b64be", "#1757ac", "#0f4a96", "#0e3d7e"]
CMAP = LinearSegmentedColormap.from_list("mavi", RAMP)
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": AXIS,
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
LANDMARKS = {"taksim": (41.0370, 28.9850), "sultanahmet": (41.0054, 28.9768)}


def titled(ax, title, subtitle=None):
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold",
                 pad=18 if subtitle else 6)
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


def km_to(lat, lon, point):
    lat0, lon0 = np.radians(point[0]), np.radians(point[1])
    lat, lon = np.radians(lat), np.radians(lon)
    a = np.sin((lat - lat0) / 2) ** 2 + np.cos(lat) * np.cos(lat0) * np.sin((lon - lon0) / 2) ** 2
    return 2 * 6371 * np.arcsin(np.sqrt(a))


def r2_of_groups(values, groups):
    """Grup ortalamalarının açıkladığı varyans payı (eta kare)."""
    means = values.groupby(groups, observed=True).transform("mean")
    return ((means - values.mean()) ** 2).sum() / ((values - values.mean()) ** 2).sum()


train = pd.read_pickle(PROCESSED / "train.pkl")
y = train[TARGET]
logy = np.log(y)
rel = y / train.groupby(["room_type", "accommodates"])[TARGET].transform("median")
for name, point in LANDMARKS.items():
    train[f"{name}_km"] = km_to(train["latitude"], train["longitude"], point)
train["merkez_km"] = train[[f"{n}_km" for n in LANDMARKS]].min(axis=1)
answers = {}

# E01: Harita
lon_lo, lon_hi = train["longitude"].quantile([0.10, 0.90])
lat_lo, lat_hi = train["latitude"].quantile([0.10, 0.90])
pad_lon, pad_lat = 0.6 * (lon_hi - lon_lo), 0.6 * (lat_hi - lat_lo)
geo = json.loads((ROOT / "data" / "raw" / "istanbul_neighbourhoods_2026-09-25.geojson")
                 .read_text(encoding="utf-8"))
aspect = 1 / np.cos(np.radians(41.0))
map_h = 5.4 * aspect * (lat_hi - lat_lo + 2 * pad_lat) / (lon_hi - lon_lo + 2 * pad_lon)
fig, ax = plt.subplots(figsize=(6.3, map_h + 0.9))
for feature in geo["features"]:
    for polygon in feature["geometry"]["coordinates"]:
        ring = np.asarray(polygon[0])
        ax.plot(ring[:, 0], ring[:, 1], color=AXIS, lw=0.5, zorder=1)
order = np.argsort(y.to_numpy())
lo, hi = y.quantile([0.02, 0.98])
sc = ax.scatter(train["longitude"].to_numpy()[order], train["latitude"].to_numpy()[order],
                c=y.to_numpy()[order], cmap=CMAP, norm=LogNorm(lo, hi), s=2.2, linewidths=0, zorder=2)
x0, x1 = lon_lo - pad_lon, lon_hi + pad_lon
y0, y1 = lat_lo - pad_lat, lat_hi + pad_lat
for feature in geo["features"]:
    largest = max((np.asarray(poly[0]) for poly in feature["geometry"]["coordinates"]), key=len)
    cx, cy = largest[:, 0].mean(), largest[:, 1].mean()
    if x0 + 0.03 < cx < x1 - 0.03 and y0 + 0.01 < cy < y1 - 0.01:
        ax.text(cx, cy, feature["properties"]["neighbourhood"], fontsize=7, color=INK2, ha="center",
                va="center", zorder=3, path_effects=[pe.withStroke(linewidth=2.5, foreground="white")])
inside = train["longitude"].between(x0, x1) & train["latitude"].between(y0, y1)
ax.set_xlim(x0, x1)
ax.set_ylim(y0, y1)
ax.set_aspect(aspect)
ax.set_xticks([])
ax.set_yticks([])
for side in ["left", "bottom"]:
    ax.spines[side].set_visible(False)
cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.02)
cb.set_label("Liste fiyatı (TL, log ölçek)", color=INK2)
cb.set_ticks([t for t in [1500, 2000, 3000, 5000, 10000, 20000, 40000] if lo <= t <= hi])
cb.set_ticklabels([num(t) for t in cb.get_ticks()])
cb.ax.minorticks_off()
cb.outline.set_edgecolor(AXIS)
titled(ax, "Eğitim kümesindeki ilanlar ve liste fiyatı",
       f"Merkez bölge; eğitimdeki ilanların {pct(inside.mean())} kadarı bu çerçevede. Gri çizgiler ilçe sınırları.")
save(fig, FIGURES / "sekil_harita.png")
plt.close(fig)
top10 = y >= y.quantile(0.9)
d_top, d_rest = train.loc[top10, "merkez_km"].median(), train.loc[~top10, "merkez_km"].median()
rel_by_district = rel.groupby(train["neighbourhood_cleansed"]).agg(["median", "size"])
rel_by_district = rel_by_district[rel_by_district["size"] >= 30].sort_values("median")
rel_by_district.to_csv(TABLES / "e01_ilce_goreli_fiyat.csv", encoding="utf-8-sig")
closer = "merkeze daha yakın" if d_top < d_rest else "merkeze daha yakın değil"
answers["E01"] = (
                  f"En pahalı %10'luk dilim {closer}: merkeze (Taksim ya da Sultanahmet) medyan uzaklık "
                  f"bu dilimde {dec(d_top, 1)} km, diğer ilanlarda {dec(d_rest, 1)} km. Boyut ve oda tipi "
                  "ayıklanınca göreli fiyatı en yüksek ilçeler: "
                  + ", ".join(f"{d} {dec(m)}" for d, m in rel_by_district["median"].tail(5)[::-1].items())
                  + "; en düşük: " + ", ".join(f"{d} {dec(m)}" for d, m in rel_by_district["median"].head(3).items())
                  + ".")

# E02: İlçe ve oda tipi
by_district = train.groupby("neighbourhood_cleansed")[TARGET].agg(["median", "size"])
big = by_district[by_district["size"] >= 30].sort_values("median")
by_district.sort_values("median", ascending=False).to_csv(TABLES / "e02_ilce_fiyat.csv",
                                                           encoding="utf-8-sig")
fig, ax = plt.subplots(figsize=(6.3, 0.22 * len(rel_by_district) + 1.2))
labels = [f"{d} ({num(n)})" for d, n in zip(rel_by_district.index, rel_by_district["size"])]
ax.barh(labels, rel_by_district["median"], height=0.72, color=BLUE, edgecolor="white", linewidth=1)
ax.axvline(1, color=INK, lw=1, ls="--")
ax.set_xlabel("Medyan göreli fiyat (1 = aynı oda tipi ve kapasitedeki ilanların medyanı)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.xaxis.set_major_locator(matplotlib.ticker.MultipleLocator(0.2))
ax.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: dec(v, 1)))
titled(ax, "İlçelere göre göreli fiyat",
       f"Boyut ve oda tipinin etkisi ayıklandı. En az 30 ilanı olan {len(rel_by_district)} ilçe; "
       "parantez içinde ilan sayısı.")
save(fig, FIGURES / "sekil_ilce_fiyat.png")
plt.close(fig)
by_room = train.groupby("room_type")[TARGET].agg(["median", "size"]).sort_values("median")
by_room.to_csv(TABLES / "e02_oda_tipi_fiyat.csv", encoding="utf-8-sig")
answers["E02"] = (
                  f"En az 30 ilanı olan ilçelerde medyan liste fiyatı {big.index[0]} ilçesinde "
                  f"{num(big['median'].iloc[0])} TL, {big.index[-1]} ilçesinde "
                  f"{num(big['median'].iloc[-1])} TL (bu ilçede medyan kapasite "
                  f"{train.loc[train['neighbourhood_cleansed'] == big.index[-1], 'accommodates'].median():g} "
                  f"kişi, tüm eğitimde {train['accommodates'].median():g}). İlçe tek başına log fiyat varyansının "
                  f"{pct(r2_of_groups(logy, train['neighbourhood_cleansed']))} kadarını, oda tipi "
                  f"{pct(r2_of_groups(logy, train['room_type']))} kadarını açıklıyor. Oda tipine göre "
                  "medyan: " + ", ".join(f"{r} {num(m)} TL" for r, m in by_room["median"].items())
                  + ".")

# E03 ve E09: Korelasyonlar (Spearman)
candidates = feature_columns("sayisal") + feature_columns("ikili")
engineered = ["merkez_km", "taksim_km", "sultanahmet_km"]
rho = train[candidates + engineered].corrwith(logy, method="spearman").dropna()
rho.rename("spearman_rho").to_frame().assign(
    aday_ozellik=lambda d: d.index.isin(engineered)).sort_values(
    "spearman_rho", key=np.abs, ascending=False).to_csv(TABLES / "e03_korelasyon.csv",
                                                        encoding="utf-8-sig")
top = rho.reindex(rho.abs().sort_values(ascending=False).index).head(20)[::-1]
fig, ax = plt.subplots(figsize=(6.3, 5.2))
names = [f"{c} (aday)" if c in engineered else c for c in top.index]
ax.barh(names, top.values, height=0.72, color=BLUE, edgecolor="white", linewidth=1)
ax.axvline(0, color=AXIS, lw=0.8)
ax.set_xlabel("Log liste fiyatıyla Spearman korelasyonu")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
titled(ax, "Log liste fiyatıyla en güçlü ilişkili 20 özellik",
       "'aday': koordinatlardan bu analizde türetildi, henüz modele girmiyor"
       if any(c in engineered for c in top.index) else None)
save(fig, FIGURES / "sekil_korelasyon.png")
plt.close(fig)
strongest = rho.drop(engineered).reindex(rho.drop(engineered).abs()
                                         .sort_values(ascending=False).index).head(5)
answers["E03"] = (
                  "En güçlü ilişkili beş özellik (Spearman ρ): "
                  + ", ".join(f"{c} {dec(v)}" for c, v in strongest.items())
                  + (". İlk dördün hepsi büyüklük ve kapasite sütunu."
                     if set(strongest.index[:4]) <= {"accommodates", "bedrooms", "beds", "bath_count"}
                     else "."))
dist_bins = pd.cut(train["merkez_km"], [0, 1, 2, 3, 5, 10, 20, np.inf])
by_dist = rel.groupby(dist_bins, observed=True).agg(["median", "size"])
by_dist.to_csv(TABLES / "e09_uzaklik_goreli_fiyat.csv", encoding="utf-8-sig")
stronger = abs(rho["merkez_km"]) > max(abs(rho["latitude"]), abs(rho["longitude"]))
peak = by_dist["median"].idxmax()
medians = by_dist["median"].to_numpy()
monotone = bool(np.all(np.diff(medians) >= 0) or np.all(np.diff(medians) <= 0))
eta_dist, eta_district = r2_of_groups(logy, dist_bins), r2_of_groups(logy, train["neighbourhood_cleansed"])
answers["E09"] = (
                  f"Merkeze uzaklığın tekdüze ilişkisi enlem ve boylamınkinden "
                  f"{'güçlü' if stronger else 'güçlü değil'}: merkeze uzaklık ρ = "
                  f"{dec(rho['merkez_km'])}, enlem {dec(rho['latitude'])}, boylam {dec(rho['longitude'])}. "
                  + (f"Ancak ilişki tekdüze değil: göreli fiyat medyanı en yakın dilimde "
                     f"{dec(medians[0])}, {peak.left:g}-{peak.right:g} km diliminde {dec(medians.max())}, en uzak "
                     f"dilimde {dec(medians[-1])}. Spearman bu tür ilişkiyi küçük gösterir. "
                     if not monotone else "İlişki dilimlerde tekdüze. ")
                  + f"Uzaklık dilimleri log fiyat varyansının {pct(eta_dist)} kadarını açıklıyor (ilçe "
                  f"{pct(eta_district)}). Merkeze uzaklık doğrusal olmayan modeller için aday özellik "
                  "olarak kalıyor; katkısı ablasyonla ölçülecek.")

# E04: Kişi kapasitesi
cap = train.groupby("accommodates")[TARGET].agg(
    median="median", q25=lambda s: s.quantile(0.25), q75=lambda s: s.quantile(0.75), n="size")
cap = cap[cap["n"] >= 20]
slope_small = np.polyfit(cap.loc[cap.index <= 6].index, np.log(cap.loc[cap.index <= 6, "median"]), 1)[0]
slope_big = np.polyfit(cap.loc[cap.index >= 6].index, np.log(cap.loc[cap.index >= 6, "median"]), 1)[0]
fig, ax = plt.subplots(figsize=(6.3, 3.2))
ax.fill_between(cap.index, cap["q25"], cap["q75"], color=BLUE_LIGHT, lw=0)
ax.plot(cap.index, cap["median"], color=BLUE, lw=2, marker="o", ms=4.5,
        mec="white", mew=1)
ax.set_yscale("log")
ax.yaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: num(v)))
ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
ax.set_yticks([t for t in [1000, 2000, 3000, 5000, 10000, 20000, 30000]
               if cap["q25"].min() * 0.8 <= t <= cap["q75"].max() * 1.2])
ax.set_xlabel("Kişi kapasitesi (accommodates)")
ax.set_ylabel("Liste fiyatı (TL, log ölçek)")
ax.set_xticks(cap.index)
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
titled(ax, "Kişi kapasitesine göre liste fiyatı",
       "Çizgi: medyan; açık bant: ilanların ortadaki yarısı (çeyrekler arası). En az 20 ilanı olan değerler.")
save(fig, FIGURES / "sekil_kisi_sayisi.png")
plt.close(fig)
# Oda tipi karışmasın diye eğim yalnızca tüm ev/daire ilanlarında, ilan sayısıyla ağırlıklı
homes = train[train["room_type"] == "Entire home/apt"]
hcap = homes.groupby("accommodates")[TARGET].agg(median="median", n="size").query("n >= 20")


def weighted_slope(part):
    return np.exp(np.polyfit(part.index, np.log(part["median"]), 1, w=np.sqrt(part["n"]))[0]) - 1


g_small, g_big = weighted_slope(hcap[hcap.index <= 6]), weighted_slope(hcap[hcap.index >= 6])
bends = g_big < 0.6 * g_small
answers["E04"] = (
                  f"Tüm ev/daire ilanlarında (oda tipi sabit), kapasitesi bir kişi fazla olan ilanların "
                  f"medyan liste fiyatı 1-6 kişi aralığında ortalama {pct(g_small)}, 6 kişiden sonra "
                  f"{pct(g_big)} daha yüksek (ilan sayısıyla ağırlıklı eğim; nedensel değil, birlikte "
                  "değişim). "
                  + ("Log ölçekte eğim kapasite büyüdükçe belirgin azalıyor; kapasiteye tek bir doğrusal "
                     "terim bu kırılmayı temsil edemez. " if bends else
                     "Log ölçekte eğim belirgin biçimde değişmiyor."))

# E05: Neredeyse kopya özellik çiftleri
corr = train[candidates].corr(method="spearman")
pairs = [(a, b, corr.loc[a, b]) for i, a in enumerate(candidates) for b in candidates[i + 1:]
         if pd.notna(corr.loc[a, b]) and abs(corr.loc[a, b]) >= 0.9]
pairs_df = pd.DataFrame(pairs, columns=["ozellik_1", "ozellik_2", "spearman_rho"]).sort_values(
    "spearman_rho", key=np.abs, ascending=False)
pairs_df.to_csv(TABLES / "e05_yuksek_korelasyon.csv", index=False, encoding="utf-8-sig")
answers["E05"] = (
                  (f"|ρ| >= 0,9 olan {len(pairs_df)} çift var; en güçlüleri: "
                   + ", ".join(f"{r.ozellik_1} ~ {r.ozellik_2} ({dec(r.spearman_rho)})"
                               for r in pairs_df.head(4).itertuples())
                   + ". Bu çiftler doğrusal modelde katsayıları kararsızlaştırabilir; ağaç modellerinde "
                   "bilgi eklemezler." if len(pairs_df) else "|ρ| >= 0,9 olan çift yok.")
)

# E06: Ev sahibi
bins = pd.cut(train["calculated_host_listings_count"], [0, 1, 4, 9, 49, np.inf],
              labels=["1", "2-4", "5-9", "10-49", "50+"])
host = rel.groupby(bins, observed=True).agg(["median", "size"])
host.to_csv(TABLES / "e06_ev_sahibi.csv", encoding="utf-8-sig")
superhost = rel.groupby(train["host_is_superhost"]).median()
answers["E06"] = (
                  "Göreli fiyat medyanı, ev sahibinin ilan sayısına göre: "
                  + ", ".join(f"{k} ilan {dec(v['median'])} ({num(v['size'])} ilan)"
                              for k, v in host.iterrows())
                  + f". Süper ev sahibinde {dec(superhost.get(1.0, np.nan))}, diğerlerinde "
                  f"{dec(superhost.get(0.0, np.nan))}.")

# E07: Olanaklar
n = len(train)
counts = Counter(a for items in train["amenities_list"] for a in set(items))
common = [a for a, c in counts.items() if 0.05 * n <= c <= 0.95 * n]
has = {a: train["amenities_list"].map(lambda items, a=a: a in items) for a in common}
lift = pd.DataFrame({"olanak": common,
                     "ilan_payi": [has[a].mean() for a in common],
                     "goreli_fiyat_oran": [rel[has[a]].median() / rel[~has[a]].median()
                                           for a in common]}).sort_values("goreli_fiyat_oran")
lift.to_csv(TABLES / "e07_olanaklar.csv", index=False, encoding="utf-8-sig")
n_amen = train["amenities_list"].map(len)
answers["E07"] = (
                  f"İlanların %5 ile %95'inde geçen {len(common)} olanak incelendi. Olanak sayısı ile log "
                  f"fiyat arasında ρ = {dec(n_amen.corr(logy, method='spearman'))}. Olanağı olan "
                  "ilanların göreli fiyat medyanı, olmayanlara oranla en yüksek: "
                  + ", ".join(f"{r.olanak} (x{dec(r.goreli_fiyat_oran)})"
                              for r in lift.tail(3)[::-1].itertuples())
                  + "; en düşük: " + ", ".join(f"{r.olanak} (x{dec(r.goreli_fiyat_oran)})"
                                               for r in lift.head(2).itertuples())
                  + ". Ham ilişki; ilçe ve diğer etkiler ayıklanmadı.")

# E08: Yorumsuz ilanlar
no_rev = train["number_of_reviews"].eq(0)
answers["E08"] = (
                  f"Hiç yorumu olmayan ilanlarda göreli fiyat medyanı {dec(rel[no_rev].median())}, "
                  f"yorumu olanlarda {dec(rel[~no_rev].median())}. "
                  + ("Yorum yokluğu fiyatla ilişkili bir bilgi; ön işlemede eksiklik göstergesiyle "
                     "korunması ablasyonla sınanacak."
                     if abs(rel[no_rev].median() - rel[~no_rev].median()) >= 0.1 else
                     "Fark küçük; yorum yokluğu fiyat hakkında belirgin bilgi taşımıyor."))

# --- Dağılım biçimi, aykırı değerler ve kategorik ilişkiler (yalnızca eğitim) -----------------
plt.rcParams["font.family"] = ["Segoe UI", "Segoe UI Symbol"]
train = pd.read_pickle(PROCESSED / "train.pkl")

# Çarpıklık ve basıklık (pandas: basıklık = fazlalık basıklığı); |çarpıklık| > 1 ise log1p sonrası çarpıklık
skew_rows = []
for c in [TARGET] + feature_columns("sayisal"):
    v = train[c].astype(float).dropna()
    row = {"ozellik": c, "carpiklik": float(v.skew()), "basiklik": float(v.kurtosis()), "log1p_sonrasi": np.nan}
    if abs(row["carpiklik"]) > 1 and v.min() >= 0:
        row["log1p_sonrasi"] = float(np.log1p(v).skew())
    skew_rows.append(row)
e13 = pd.DataFrame(skew_rows)
e13 = pd.concat([e13.iloc[:1], e13.iloc[1:].reindex(e13.iloc[1:]["carpiklik"].abs().sort_values(ascending=False).index)])
e13.to_csv(TABLES / "e13_carpiklik_basiklik.csv", index=False, encoding="utf-8-sig")


# IQR ile Z-skoru: hedefte kaç aykırı; maskeleme etkisi
def outliers(v):
    q1, q3 = np.percentile(v, [25, 75])
    iqr_mask = (v < q1 - 1.5 * (q3 - q1)) | (v > q3 + 1.5 * (q3 - q1))
    z_mask = np.abs((v - v.mean()) / v.std()) > 3
    return iqr_mask, z_mask


tl = train[TARGET].to_numpy(dtype=float)
rows = []
for scale, v in (("TL", tl), ("log", np.log(tl))):
    iqr_mask, z_mask = outliers(v)
    rows.append({"olcek": scale, "iqr_aykiri": int(iqr_mask.sum()), "z_aykiri": int(z_mask.sum()),
                 "ortalama": float(v.mean()), "std": float(v.std()),
                 "ortalama_iqr_aykirisiz": float(v[~iqr_mask].mean()), "std_iqr_aykirisiz": float(v[~iqr_mask].std()),
                 "z_esigi_ust": float(v.mean() + 3 * v.std()), "iqr_ust": float(np.percentile(v, 75) + 1.5 * (
                     np.percentile(v, 75) - np.percentile(v, 25)))})
e14 = pd.DataFrame(rows)
e14.to_csv(TABLES / "e14_aykiri_iqr_z.csv", index=False, encoding="utf-8-sig")

# Kategorik ilişkiler: Cramér's V (bias düzeltmesiz)
cats = feature_columns("kategorik") + feature_columns("ikili")
vrows = []
for i, a in enumerate(cats):
    for b in cats[i + 1:]:
        tab = pd.crosstab(train[a], train[b])
        if min(tab.shape) < 2:
            continue
        chi2 = chi2_contingency(tab, correction=False)[0]
        vrows.append({"degisken_1": a, "degisken_2": b, "cramers_v": float(np.sqrt(chi2 / (tab.values.sum() * (min(tab.shape) - 1)))),
                      "satir": tab.shape[0], "sutun": tab.shape[1]})
e15 = pd.DataFrame(vrows).sort_values("cramers_v", ascending=False)
e15.to_csv(TABLES / "e15_cramers_v.csv", index=False, encoding="utf-8-sig")

# Şekil: oda tipine göre kutu grafiği ve özellikler arası Spearman ısı haritası
room_tr = {"Entire home/apt": "Tüm ev/daire", "Private room": "Özel oda", "Hotel room": "Otel odası",
           "Shared room": "Paylaşılan oda"}
order = train.groupby("room_type")[TARGET].median().sort_values().index.tolist()
fig, ax = plt.subplots(figsize=(6.3, 2.9))
data = [np.log(train.loc[train["room_type"] == r, TARGET]) for r in order]
bp = ax.boxplot(data, vert=False, widths=0.55, patch_artist=True, whis=1.5,
                flierprops={"marker": "o", "markersize": 2, "markerfacecolor": "#a1a1aa", "markeredgecolor": "none"},
                medianprops={"color": INK, "lw": 1.4}, boxprops={"facecolor": "#cfe3f9", "edgecolor": BLUE},
                whiskerprops={"color": BLUE}, capprops={"color": BLUE})
ax.set_yticks(range(1, len(order) + 1), [f"{room_tr.get(r, r)} (n={(train['room_type'] == r).sum():,})".replace(",", ".")
                                         for r in order])
box_ticks = [1000, 3000, 10000, 30000, 100000, 500000]
ax.set_xticks(np.log(box_ticks), [f"{t / 1000:g} bin" for t in box_ticks])
ax.set_xlabel("Gecelik liste fiyatı (TL, log ölçek)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_title("Oda tipine göre liste fiyatı (eğitim kümesi)", loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=16)
ax.text(0, 1.01, "Kutu: çeyrekler arası (IQR); çizgi: medyan; bıyık: 1,5 x IQR; noktalar: IQR dışı ilanlar",
        transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
save(fig, FIGURES / "sekil_kutu_grafigi.png")
plt.close(fig)

num_cols = feature_columns("sayisal")
rho_t = train[num_cols].corrwith(np.log(train[TARGET]), method="spearman").abs().sort_values(ascending=False)
top = rho_t.head(11).index.tolist()
corr = train[top].assign(**{"log fiyat": np.log(train[TARGET])}).corr(method="spearman")
cmap = LinearSegmentedColormap.from_list("ayrisan", [ORANGE, "#ffffff", BLUE])
fig, ax = plt.subplots(figsize=(6.3, 5.4))
im = ax.imshow(corr.to_numpy(), cmap=cmap, vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)), corr.columns, rotation=55, ha="right", fontsize=7.5)
ax.set_yticks(range(len(corr)), corr.columns, fontsize=7.5)
for i in range(len(corr)):
    for j in range(len(corr)):
        val = corr.iat[i, j]
        ax.text(j, i, dec(val, 2), ha="center", va="center", fontsize=6.2, color=INK if abs(val) < 0.75 else "white")
ax.spines[:].set_visible(False)
cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
cb.set_label("Spearman ρ", color=INK2)
cb.outline.set_visible(False)
ax.set_title("Özellikler arası Spearman korelasyonu (eğitim kümesi)", loc="left", color=INK, fontsize=9.5,
             fontweight="bold", pad=16)
ax.text(0, 1.01, "Log fiyatla en güçlü ilişkili 11 sayısal özellik ve hedef",
        transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
save(fig, FIGURES / "sekil_korelasyon_isi.png")
plt.close(fig)

# Bulgu cümleleri
pd.DataFrame(list(answers.items()), columns=["id", "bulgu"]).to_csv(
    TABLES / "e_bulgular.csv", index=False, encoding="utf-8-sig")
for qid, result in answers.items():
    print(f"{qid}: {result}\n")
print(e13.head(9).round(2).to_string(index=False))
print(e14.round(2).to_string(index=False))
print(e15.head(5).round(3).to_string(index=False))
