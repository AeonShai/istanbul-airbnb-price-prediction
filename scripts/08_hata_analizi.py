"""Adım 8: Test tahminleri üzerinde hata analizi (tekrar çalıştırılabilir; testi yeniden ölçmez).

Girdi: 07'nin kaydettiği tahminler (data/processed/h01_test_tahminleri.pkl). Hata, log fiyat
farkıdır: r = log(tahmin) - log(gerçek); pozitif r fazla tahmin demektir. "Kötü" tahmin: mutlak
hatası en büyük %10; "iyi" tahmin: mutlak hatası medyanın altındaki %50.
Bulgu ve öneri cümlelerini sayılara bakarak kurar ve tables/h_bulgular.csv dosyasına yazar.
Ayrıca test sonucunun ev sahibi kümeli bootstrap güven aralığını (t02), artık özetini (t03)
ve artık şeklini üretir. Test kümesi yeniden ölçülmez; yalnızca kaydedilmiş tahminler kullanılır.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, GROUP, PROCESSED, RANDOM_STATE, TABLES, TARGET  # noqa: E402
from src.evaluate import metrics  # noqa: E402
from src.fmt import dec, num, pct  # noqa: E402
from src.models import GroupMedianRegressor  # noqa: E402
from src.plot import save  # noqa: E402
from src.preprocess import LANDMARKS, _km  # noqa: E402

parser = argparse.ArgumentParser()
parser.add_argument("--tahminler", default=str(PROCESSED / "h01_test_tahminleri.pkl"))
parser.add_argument("--cikti", default=None, help="prova için ayrı klasör; verilmezse proje klasörleri")
args = parser.parse_args()
out = Path(args.cikti) if args.cikti else None
tab_dir, fig_dir = (out, out) if out else (TABLES, FIGURES)

pred = pd.read_pickle(args.tahminler)
train = pd.read_pickle(PROCESSED / "train.pkl")
y = pred[TARGET].to_numpy()
p = np.clip(pred["tahmin"].to_numpy(), 1, None)
r = np.log(p) - np.log(y)
ape = np.abs(p - y) / y
abs_r = np.abs(r)
bad = abs_r >= np.quantile(abs_r, 0.9)
good = abs_r <= np.median(abs_r)

# Göreli fiyat: aynı oda tipi ve kapasitedeki EĞİTİM ilanlarının medyanına oran
full_med = train.groupby(["room_type", "accommodates"])[TARGET].median()
room_med = train.groupby("room_type")[TARGET].median()
keys = pd.MultiIndex.from_frame(pred[["room_type", "accommodates"]])
ref = pd.Series(full_med.reindex(keys).to_numpy(), index=pred.index).fillna(pred["room_type"].map(room_med))
log_rel = np.abs(np.log(y / ref.to_numpy()))
pt_counts = train["property_type"].value_counts()
center_km = np.minimum(*[_km(pred["latitude"], pred["longitude"], pt) for pt in LANDMARKS.values()])

# 1) Dağılım ve fiyat aralıkları
deciles = pd.qcut(y, 10, labels=False)
ranges = pd.DataFrame({"dilim": deciles + 1, "fiyat": y, "r": r, "ape": ape}).groupby("dilim").agg(
    alt_tl=("fiyat", "min"), ust_tl=("fiyat", "max"), medyan_tl=("fiyat", "median"), n=("fiyat", "size"),
    mdape=("ape", "median"), medyan_hata_log=("r", "median"),
    q25_hata_log=("r", lambda s: s.quantile(0.25)), q75_hata_log=("r", lambda s: s.quantile(0.75)),
    fazla_tahmin_payi=("r", lambda s: (s > 0).mean())).reset_index()
ranges.to_csv(tab_dir / "h02_hata_araliklari.csv", index=False, encoding="utf-8-sig")

# 2) Kötü ve iyi tahminlerin özellikleri
shares = {
    "hiç yorumu yok": pred["number_of_reviews"].eq(0),
    "yer tutucu deseni (yorum yok, yılın 300+ günü müsait)": pred["number_of_reviews"].eq(0) & pred["availability_365"].gt(300),
    "süper ev sahibi": pred["host_is_superhost"].eq(1),
    "tüm ev/daire": pred["room_type"].eq("Entire home/apt"),
    "özel oda": pred["room_type"].eq("Private room"),
    "otel odası": pred["room_type"].eq("Hotel room"),
    "nadir mülk tipi (eğitimde 10'dan az)": pred["property_type"].map(pt_counts).fillna(0).lt(10),
    "indirimli teklif": pred["indirim_orani"].gt(0),
}
means = {
    "fiyatın emsallerinden uzaklığı (|log göreli fiyat|)": pd.Series(log_rel, index=pred.index),
    "kişi kapasitesi": pred["accommodates"],
    "yorum sayısı": pred["number_of_reviews"],
    "yıllık müsaitlik (gün)": pred["availability_365"],
    "minimum gece": pred["minimum_nights"],
    "ev sahibinin ilan sayısı": pred["calculated_host_listings_count"],
    "merkeze uzaklık (km)": pd.Series(center_km, index=pred.index),
    "olanak sayısı": pred["amenities_list"].map(len),
}
rows = []
for name, s in shares.items():
    b, g = s[bad].mean(), s[good].mean()
    rows.append({"ozellik": name, "tur": "oran", "kotu": b, "iyi": g, "fark": b - g,
                 "standart_fark": (b - g) / np.sqrt(max(s.mean() * (1 - s.mean()), 1e-9))})
for name, s in means.items():
    s = s.astype(float)
    b, g = s[bad].mean(), s[good].mean()
    rows.append({"ozellik": name, "tur": "ortalama", "kotu": b, "iyi": g, "fark": b - g,
                 "standart_fark": (b - g) / (s.std() or 1)})
compare = pd.DataFrame(rows).sort_values("standart_fark", key=np.abs, ascending=False)
compare.to_csv(tab_dir / "h03_kotu_iyi_karsilastirma.csv", index=False, encoding="utf-8-sig")

# 3) Gruplara göre hata
groups = []
for col, label in [("room_type", "oda tipi"), ("neighbourhood_cleansed", "ilçe")]:
    g = pd.DataFrame({"grup": pred[col], "ape": ape, "r": r}).groupby("grup").agg(
        n=("ape", "size"), mdape=("ape", "median"), medyan_hata_log=("r", "median")).reset_index()
    groups.append(g[g["n"] >= 30].assign(degisken=label))
by_group = pd.concat(groups).sort_values("mdape", ascending=False)
by_group.to_csv(tab_dir / "h04_gruplara_gore_hata.csv", index=False, encoding="utf-8-sig")

# Şekil: hata dağılımı ve fiyat dilimine göre sapma
INK, INK2, GRID, BLUE = "#191919", "#666666", "#e7e7e7", "#257de0"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
pct_ticks = [-0.5, -0.25, 0, 0.25, 0.5, 1.0]
tick_pos, tick_lab = np.log1p(pct_ticks), ["-%50", "-%25", "0", "+%25", "+%50", "+%100"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(6.3, 3.3), gridspec_kw={"width_ratios": [1, 1.25]})
ax1.hist(np.clip(r, np.log(0.3), np.log(3)), bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
ax1.axvline(0, color=INK, lw=0.8)
ax1.set_xticks(np.log([0.5, 1, 2]), ["-%50", "0", "+%100"], fontsize=7.5)
ax1.set_xlabel("Tahminin gerçek fiyattan sapması (log ölçek)")
ax1.set_ylabel("İlan sayısı")
ax1.yaxis.grid(True, color=GRID, lw=0.6)
ax1.set_axisbelow(True)
ax1.set_title("Hata dağılımı", loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=16)
ax1.text(0, 1.01, "Kenarlardaki çubuklar: 1/3 altı ve 3 kat üstü", transform=ax1.transAxes, fontsize=7,
         color=INK2, va="bottom")
ax2.errorbar(ranges["dilim"], ranges["medyan_hata_log"],
             yerr=[ranges["medyan_hata_log"] - ranges["q25_hata_log"], ranges["q75_hata_log"] - ranges["medyan_hata_log"]],
             fmt="o", color=BLUE, ms=5, mec="white", lw=1.2, capsize=2)
ax2.axhline(0, color=INK, lw=0.8)
ax2.set_xticks(ranges["dilim"], [f"{v / 1000:.1f}".replace(".", ",") for v in ranges["medyan_tl"]], fontsize=7.5)
ax2.set_xlabel("Gerçek fiyat dilimi (dilim medyanı, bin TL)")
ax2.set_yticks(tick_pos[:5], tick_lab[:5], fontsize=7.5)
ax2.set_ylabel("Tahmin / gerçek (medyan ve çeyrekler)")
ax2.yaxis.grid(True, color=GRID, lw=0.6)
ax2.set_axisbelow(True)
ax2.set_title("Fiyat dilimine göre sapma", loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=16)
ax2.text(0, 1.01, "Nokta: medyan; çubuk: ilanların ortadaki yarısı", transform=ax2.transAxes, fontsize=7,
         color=INK2, va="bottom")
save(fig, fig_dir / "sekil_hata_dagilimi.png")
plt.close(fig)

# Bulgular: her biri sayıya bağlı; tutmayan bulgu yazılmaz
middle = ranges.loc[ranges["dilim"].between(4, 7), "mdape"].mean()
first, last = ranges.iloc[0], ranges.iloc[-1]
findings, suggestions = [], []
if first["mdape"] > 1.3 * middle and last["mdape"] > 1.3 * middle:
    direction = []
    if first["medyan_hata_log"] > 0:
        direction.append(f"en ucuz dilimde fazla tahmin (medyan +%{100 * (np.exp(first['medyan_hata_log']) - 1):.0f})")
    if last["medyan_hata_log"] < 0:
        direction.append(f"en pahalı dilimde eksik tahmin (medyan -%{100 * (1 - np.exp(last['medyan_hata_log'])):.0f})")
    findings.append(("Hata fiyatın uçlarında büyüyor",
                     f"Medyan yüzde hata en ucuz dilimde {pct(first['mdape'])}, en pahalı dilimde "
                     f"{pct(last['mdape'])}, ortadaki dilimlerde {pct(middle)}. "
                     + (("Sapma sistematik: " + " ve ".join(direction) + "; model tahminleri ortaya çekiyor.")
                        if direction else "Sapmanın yönü dilimlerde tutarlı değil.")))
    suggestions.append(("Uçlar için kayıp fonksiyonu ve ağırlık",
                        "Uçlardaki sistematik sapma için kantil regresyonla aralık tahmini ya da fiyat dilimine göre "
                        "örnek ağırlıklandırma denenebilir; ayrıca uç fiyatlı ilanlar için ayrı bir model."))
ph = compare.set_index("ozellik").loc["yer tutucu deseni (yorum yok, yılın 300+ günü müsait)"]
if ph["kotu"] > 1.5 * ph["iyi"]:
    findings.append(("Kötü tahminlerde 'yer tutucu' fiyatlı ilanlar fazla",
                     f"Hiç yorumu olmayan ve yılın 300+ günü müsait ilanların payı kötü tahminlerde "
                     f"{pct(ph['kotu'])}, iyi tahminlerde {pct(ph['iyi'])}. Bu ilanların fiyatı kiralama "
                     "olmadığı için piyasayı yansıtmıyor olabilir (VK05)."))
    suggestions.append(("Yer tutucu ilanları ayırmak",
                        "Hiç kiralanmamış ve sürekli müsait ilanlar için bir işaret özelliği eklemek ya da bu ilanları "
                        "eğitimden çıkarmak denenebilir; etkisi ablasyonla ölçülmeli."))
rel = compare.set_index("ozellik").loc["fiyatın emsallerinden uzaklığı (|log göreli fiyat|)"]
if rel["kotu"] > 1.5 * rel["iyi"]:
    findings.append(("Kötü tahmin edilen ilanlar emsallerinden çok farklı fiyatlı",
                     f"Kötü tahminlerde ilanın fiyatı, eğitimdeki aynı oda tipi ve kapasitedeki ilanların "
                     f"medyanından geometrik ortalamada {dec(np.exp(rel['kotu']), 1)} kat uzak; iyi tahminlerde "
                     f"{dec(np.exp(rel['iyi']), 2)} kat. Bu kısmen tanım gereği (model emsallere yakın tahmin "
                     "ediyor), ama asıl bilgi şu: bir ilanın emsallerinden farklı fiyatlanmasının nedeni "
                     "modelin özelliklerinde yok."))
    suggestions.append(("Özelliklerde olmayan bilgi",
                        "İlan başlığı ve açıklamasından metin özellikleri (ör. 'boğaz', 'deniz manzarası', 'lüks'), "
                        "fotoğraf bilgisi ve ilçe yerine mahalle düzeyinde konum (enlem-boylam kümeleri) eklenebilir."))
top_group = by_group.iloc[0]
overall = float(np.median(ape))
if top_group["mdape"] > 1.3 * overall:
    findings.append((f"Hata bazı gruplarda belirgin büyük: {top_group['grup']}",
                     f"Medyan yüzde hata en yüksek grupta ({top_group['degisken']}: {top_group['grup']}, "
                     f"{num(top_group['n'])} ilan) {pct(top_group['mdape'])}, tüm testte {pct(overall)}. "
                     + ("Grup küçük olduğu için bu oran belirsiz. " if top_group["n"] < 100 else "")
                     + "Grup sonuçları h04 tablosunda."))
over = (r[bad] > 0).mean()
if over > 0.6 or over < 0.4:
    findings.append(("Büyük hatalar ağırlıklı olarak " + ("fazla tahmin" if over > 0.6 else "eksik tahmin"),
                     f"Kötü tahminlerin {pct(over)} kadarı fazla tahmin, {pct(1 - over)} kadarı eksik tahmin. "
                     + ("Model, gerçekte ucuz olan bazı ilanlara emsallerinin fiyatını veriyor."
                        if over > 0.6 else "Model, gerçekte pahalı olan bazı ilanları emsalleri kadar fiyatlıyor.")))
# Diğer bulguların kapsamadığı en belirgin farklar (sıralama kuralla: |standart fark| >= 0,3)
covered = {"fiyatın emsallerinden uzaklığı (|log göreli fiyat|)", "hiç yorumu yok",
           "yer tutucu deseni (yorum yok, yılın 300+ günü müsait)"}
others = compare[~compare["ozellik"].isin(covered) & (compare["standart_fark"].abs() >= 0.3)].head(3)
if len(others):
    fmt_value = lambda r_, col: dec(r_[col], 1) if r_["tur"] == "ortalama" else pct(r_[col])  # noqa: E731
    findings.append(("Kötü tahminlerde öne çıkan diğer farklar",
                     "; ".join(f"{r_['ozellik']} kötü tahminlerde {fmt_value(r_, 'kotu')}, iyi tahminlerde "
                               f"{fmt_value(r_, 'iyi')}" for _, r_ in others.iterrows())
                     + ". Sıralama kuralı: diğer bulguların kapsamadığı ve standart farkı en az 0,3 olan özellikler."))
suggestions.append(("Daha fazla veri",
                    "Öğrenme eğrisi hâlâ hafifçe iniyor (EA4); aynı şehrin başka dönem dökümleriyle eğitim verisi "
                    "büyütülebilir. Kazanç küçük olacaktır."))
note = ("Öneriler bu çalışmada uygulanmadı: test kümesi açıldıktan sonra model değişikliği test sonucunu "
        "geçersiz kılar.")
records = ([{"id": f"B{i}", "tur": "bulgu", "baslik": t, "bulgu": s}
            for i, (t, s) in enumerate(findings, start=1)]
           + [{"id": f"O{i}", "tur": "öneri", "baslik": t, "bulgu": s + " " + note}
              for i, (t, s) in enumerate(suggestions, start=1)])
pd.DataFrame(records).to_csv(tab_dir / "h_bulgular.csv", index=False, encoding="utf-8-sig")

print(f"Test: medyan yüzde hata {pct(overall)}; ±%10 içinde {pct((ape <= 0.10).mean())}, ±%25 içinde "
      f"{pct((ape <= 0.25).mean())}; medyan sapma {dec(np.median(r), 3)} (log)")
print(f"{len(findings)} bulgu, {len(suggestions)} öneri")
for rec in records:
    print(f"\n{rec['id']} [{rec['tur']}] {rec['baslik']}: {rec['bulgu']}")
print("\n" + compare.head(8).round(3).to_string(index=False))

# --- Test sonucunun belirsizliği: ev sahibi kümeli bootstrap -----------------------------
# Test yeniden ölçülmez: 07'nin kaydettiği tahminler ev sahibi kümeleriyle yeniden örneklenir.
yt = pred[TARGET].to_numpy()
pt = pred["tahmin"].to_numpy()
bt = GroupMedianRegressor().fit(train, train[TARGET].to_numpy()).predict(pred)
hosts = pred[GROUP].to_numpy()
uniq, inverse = np.unique(hosts, return_inverse=True)
members = [np.flatnonzero(inverse == i) for i in range(len(uniq))]
rng = np.random.default_rng(RANDOM_STATE)
B = 2000
draws = []
for _ in range(B):
    idx = np.concatenate([members[i] for i in rng.integers(0, len(uniq), len(uniq))])
    m, b = metrics(yt[idx], pt[idx]), metrics(yt[idx], bt[idx])
    draws.append({**m, "referans_rmse_log": b["rmse_log"], "goreli_kazanc": 1 - m["rmse_log"] / b["rmse_log"]})
draws = pd.DataFrame(draws)
point = {**metrics(yt, pt)}
point["referans_rmse_log"] = metrics(yt, bt)["rmse_log"]
point["goreli_kazanc"] = 1 - point["rmse_log"] / point["referans_rmse_log"]
t02 = pd.DataFrame([{"metrik": k, "deger": v, "alt_%95": draws[k].quantile(0.025), "ust_%95": draws[k].quantile(0.975)}
                    for k, v in point.items()])
t02["yontem"] = f"ev sahibi kümeli bootstrap, {B} tekrar, {len(uniq)} ev sahibi"
t02.to_csv(tab_dir / "t02_test_guven_araligi.csv", index=False, encoding="utf-8-sig")

# --- Test artıkları (artık = log(gerçek) - log(tahmin)) ve TL'de RMSE ile MAE ---------------
ORANGE = "#f47230"
plt.rcParams["font.family"] = ["Segoe UI", "Segoe UI Symbol"]
art = np.log(yt) - np.log(np.clip(pt, 1, None))
fig, ax = plt.subplots(figsize=(6.3, 3.2))
ax.scatter(np.log(yt), art, s=4, color=BLUE, alpha=0.25, edgecolors="none")
bins = pd.qcut(np.log(yt), 10)
med = pd.Series(art).groupby(bins, observed=True).median()
mids = pd.Series(np.log(yt)).groupby(bins, observed=True).median()
ax.plot(mids.to_numpy(), med.to_numpy(), color=ORANGE, lw=1.8, marker="o", ms=3.5, label="dilim medyanı")
ax.axhline(0, color=INK, lw=0.8)
ticks = [1000, 2000, 5000, 10000, 20000, 50000, 100000]
ax.set_xticks(np.log(ticks), [f"{t / 1000:g} bin" for t in ticks])
ax.set_xlim(np.log(800), np.log(150000))
ax.set_ylim(-2.5, 2.5)
ax.set_xlabel("Gerçek liste fiyatı (TL, log ölçek)")
ax.set_ylabel("Artık: log(gerçek) - log(tahmin)")
ax.yaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.legend(frameon=False, fontsize=7.5, loc="upper left")
ax.set_title("Test kümesinde artıklar ve gerçek fiyat", loc="left", color=INK, fontsize=9.5, fontweight="bold", pad=16)
ax.text(0, 1.01, "Pozitif artık: model gerçek fiyatın altında tahmin ediyor; eksen dışındaki az sayıda nokta gösterilmedi",
        transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
save(fig, fig_dir / "sekil_artiklar.png")
plt.close(fig)
rmse_tl = float(np.sqrt(np.mean((yt - pt) ** 2)))
t03 = pd.DataFrame([{"rmse_tl": rmse_tl, "mae_tl": float(np.mean(np.abs(yt - pt))),
                     "oran": rmse_tl / float(np.mean(np.abs(yt - pt))),
                     "artik_carpiklik": float(pd.Series(art).skew()), "artik_basiklik": float(pd.Series(art).kurtosis()),
                     "en_pahali_yuzde1_kare_hata_payi": float(np.sort((yt - pt) ** 2)[-max(1, len(yt) // 100):].sum()
                                                             / np.sum((yt - pt) ** 2))}])
t03.to_csv(tab_dir / "t03_artik_ozeti.csv", index=False, encoding="utf-8-sig")
print("\n" + t02.round(4).to_string(index=False))
print(t03.round(3).to_string(index=False))
