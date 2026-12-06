"""Adım 6: Ablasyon, öğrenme eğrisi, doğrulama eğrisi ve permütasyon önemi
(yalnızca eğitim kümesi, aynı katlar; test kümesi okunmaz).

Ablasyon: seçilen model (tables/m03_secilen_model.json) bütün ön işleme adımlarıyla referans;
her seferinde tek adım çıkarılır ya da daha basit alternatifiyle değiştirilir. Model, ayarlar
ve katlar her denemede aynıdır. Etiket kuralı: çıkarınca log-RMSE 2 standart hatadan fazla
kötüleşirse 'katkılı', iyileşirse 'zararlı', arada 'etkisiz'.
Permütasyon önemi: her katta model katın eğitim kısmıyla eğitilir, doğrulama kısmında her girdi
birimi 3 kez karıştırılır; enlem ve boylam birlikte (konum), bütün olanaklar birlikte karıştırılır.
Bulgu cümlelerini bu betik hesaplar ve tables/ea_bulgular.csv dosyasına yazar.
--yalnizca-sonuclar: deneyleri yeniden çalıştırmadan kayıtlı tablolardan şekilleri ve bulguları üretir.
--yalnizca-onem: yalnızca permütasyon önemini hesaplar (x02 tablosu ve şekli).
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from lightgbm import LGBMRegressor  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, RANDOM_STATE, TABLES, TARGET  # noqa: E402
from src.evaluate import cross_validate, cv_folds, learning_curve, paired_difference, rmse_log  # noqa: E402
from src.fmt import dec, num  # noqa: E402
from src.plot import save  # noqa: E402
from src.preprocess import STEPS, build_pipeline  # noqa: E402
from src.schema import feature_columns  # noqa: E402

LEARNING_FRACTIONS = [0.10, 0.25, 0.50, 0.75, 1.00]
ABLATIONS = {  # adım -> (çıkarılınca kullanılan ayar, açıklama)
    "feature_engineering": ({"feature_engineering": False}, "olanak ve uzaklık özellikleri yok"),
    "rare_grouping": ({"rare_grouping": False}, "nadir kategoriler gruplanmıyor"),
    "winsorize": ({"winsorize": False}, "sayısal özellikler kırpılmıyor"),
    "drop_redundant": ({"drop_redundant": False}, "neredeyse kopya özellikler atılmıyor"),
    "missing_indicator": ({"missing_indicator": False}, "eksiklik göstergesi yok, yalnızca medyan"),
    "encoding": ({"encoding": "ordinal"}, "one-hot yerine daha basit sıralı (ordinal) kodlama"),
    "scale": ({"scale": False}, "standartlaştırma yok"),
    "log_target": ({"log_target": False}, "model log fiyat yerine TL öğreniyor"),
    "trim_target": ({"trim_target": False}, "eğitimde aşırı fiyatlar kırpılmıyor"),
}
assert set(ABLATIONS) == set(STEPS)
COMPLEXITY = ("num_leaves", [4, 8, 16, 31, 63, 127, 255])
INK, INK2, GRID, BLUE, ORANGE, GRAY = "#191919", "#666666", "#e7e7e7", "#257de0", "#f47230", "#9c9c9c"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})


def titled(ax, title, subtitle=None):
    lines = subtitle.count("\n") + 1 if subtitle else 0
    ax.set_title(title, loc="left", color=INK, fontsize=10, fontweight="bold", pad=6 + 12 * lines)
    if subtitle:
        ax.text(0, 1.01, subtitle, transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")


def importance_units() -> dict[str, list[str]]:
    """Permütasyon birimi -> birlikte karıştırılan ham girdi sütunları."""
    base = feature_columns("sayisal") + feature_columns("ikili") + feature_columns("kategorik")
    units = {c: [c] for c in base if c not in ("latitude", "longitude")}
    units["konum (enlem+boylam)"] = ["latitude", "longitude"]
    units["olanaklar"] = ["amenities_list"]
    return units


def permutation_importance(fitted, X: pd.DataFrame, y, units: dict, repeats: int = 3,
                           seed: int = RANDOM_STATE) -> pd.DataFrame:
    """Her birimin ham sütunları birlikte karıştırılınca log-RMSE artışı (ortalama ve SS)."""
    rng = np.random.default_rng(seed)
    base = rmse_log(y, fitted.predict(X))
    rows = []
    for unit, cols in units.items():
        scores = []
        for _ in range(repeats):
            perm = rng.permutation(len(X))
            shuffled = X.copy()
            for c in cols:
                shuffled[c] = X[c].to_numpy()[perm]
            scores.append(rmse_log(y, fitted.predict(shuffled)) - base)
        rows.append({"birim": unit, "artis": float(np.mean(scores)), "artis_ss": float(np.std(scores))})
    return pd.DataFrame(rows).sort_values("artis", ascending=False, ignore_index=True)


def run_importance():
    """Seçilen modelin permütasyon önemi; her katın doğrulama kısmında, 5 katın ortalaması."""
    y = train[TARGET].to_numpy()
    imps = []
    for k, (fit_idx, val_idx) in enumerate(folds):
        fitted = build_pipeline(model()).fit(train.iloc[fit_idx], y[fit_idx])
        imps.append(permutation_importance(fitted, train.iloc[val_idx], y[val_idx], importance_units()).assign(kat=k))
        print(f"önem: kat {k + 1}/{len(folds)} bitti", flush=True)
    imp = pd.concat(imps).groupby("birim")["artis"].agg(["mean", "std"]).reset_index()
    imp.columns = ["birim", "artis", "kat_ss"]
    imp["kat_se"] = imp["kat_ss"] / np.sqrt(len(folds))
    imp.sort_values("artis", ascending=False).to_csv(TABLES / "x02_ozellik_onemi.csv", index=False,
                                                     encoding="utf-8-sig")


def importance_plot():
    imp = pd.read_csv(TABLES / "x02_ozellik_onemi.csv").head(15).iloc[::-1]
    with plt.rc_context({"font.family": ["Segoe UI", "Segoe UI Symbol"]}):
        fig, ax = plt.subplots(figsize=(6.3, 4.2))
        ax.barh(range(len(imp)), imp["artis"], xerr=2 * imp["kat_se"], color=BLUE, ecolor="#9aa5b1", capsize=2,
                height=0.65)
        ax.set_yticks(range(len(imp)), imp["birim"], fontsize=8)
        ax.set_xlabel("Karıştırılınca log-RMSE artışı (5 doğrulama katı ortalaması; çubuk: ± 2 SE)")
        ax.xaxis.grid(True, color=GRID, lw=0.6)
        ax.set_axisbelow(True)
        ax.set_title("Seçilen modelde en önemli 15 girdi (permütasyon önemi)", loc="left", color=INK, fontsize=9.5,
                     fontweight="bold", pad=16)
        ax.text(0, 1.01, "Konum ve olanaklar birlikte karıştırılan sütun gruplarıdır; test kümesi kullanılmadı.",
                transform=ax.transAxes, fontsize=7, color=INK2, va="bottom")
        save(fig, FIGURES / "sekil_ozellik_onemi.png")
        plt.close(fig)


ONLY = "--yalnizca-sonuclar" in sys.argv
ONLY_IMPORTANCE = "--yalnizca-onem" in sys.argv
train = pd.read_pickle(PROCESSED / "train.pkl")
folds = cv_folds(train)
selection = json.loads((TABLES / "m03_secilen_model.json").read_text(encoding="utf-8"))
assert selection["model"] == "lightgbm", "ablasyon betiği seçilen LightGBM modeli için yazıldı"
settings = selection["ayarlar"]
settings_id = json.dumps(settings, sort_keys=True)
model = lambda **over: LGBMRegressor(**{**settings, **over})  # noqa: E731

# --- Permütasyon önemi ----------------------------------------------------------
if not ONLY:
    run_importance()
importance_plot()
if ONLY_IMPORTANCE:
    print(pd.read_csv(TABLES / "x02_ozellik_onemi.csv").head(15).round(4).to_string(index=False))
    sys.exit(0)

# --- Ablasyon -----------------------------------------------------------------


def run_ablation():
    reference = cross_validate(build_pipeline(model()), train, folds)
    rows = [{"adim": "referans", "aciklama": "bütün adımlar açık", "rmse_log": reference["rmse_log"].mean(),
             "rmse_log_ss": reference["rmse_log"].std(ddof=1), "fark": 0.0, "fark_se": 0.0, "karar": "referans",
             "mae_tl": reference["mae_tl"].mean(), "mdape": reference["mdape"].mean(),
             "model_ayarlari": settings_id}]
    for step, (override, text) in ABLATIONS.items():
        result = cross_validate(build_pipeline(model(), **override), train, folds)
        diff, se = paired_difference(reference, result)  # çıkarınca - referans; pozitif = kötüleşme
        verdict = "katkılı" if diff > 2 * se else ("zararlı" if diff < -2 * se else "etkisiz")
        rows.append({"adim": step, "aciklama": text, "rmse_log": result["rmse_log"].mean(),
                     "rmse_log_ss": result["rmse_log"].std(ddof=1), "fark": diff, "fark_se": se,
                     "karar": verdict, "mae_tl": result["mae_tl"].mean(), "mdape": result["mdape"].mean(),
                     "model_ayarlari": settings_id})
        print(f"{step:20s} fark {diff:+.4f} ± {se:.4f} -> {verdict}", flush=True)
    return pd.DataFrame(rows)
ablation = pd.read_csv(TABLES / "a01_ablasyon.csv") if ONLY else run_ablation()
ablation.to_csv(TABLES / "a01_ablasyon.csv", index=False, encoding="utf-8-sig")
ref_mean = float(ablation.loc[ablation["adim"] == "referans", "rmse_log"].iloc[0])

steps_df = ablation[ablation["adim"] != "referans"].sort_values("fark")
color = {"katkılı": BLUE, "etkisiz": GRAY, "zararlı": ORANGE}
fig, ax = plt.subplots(figsize=(6.3, 3.6))
for i, r in enumerate(steps_df.itertuples()):
    ax.barh(i, r.fark, height=0.62, color=color[r.karar], edgecolor="white", linewidth=1)
    ax.errorbar(r.fark, i, xerr=2 * r.fark_se, color=INK, lw=0.9, capsize=2.5)
ax.set_yticks(range(len(steps_df)), [f"{r.aciklama}" for r in steps_df.itertuples()], fontsize=8)
ax.axvline(0, color="#c2c2c2", lw=0.8)
ax.set_xlabel("Adım çıkarılınca doğrulama log-RMSE değişimi (pozitif = kötüleşme)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
present = [k for k in color if (steps_df["karar"] == k).any()]
handles = [plt.Rectangle((0, 0), 1, 1, color=color[k]) for k in present]
ax.legend(handles, [f"{k} (adım işe yarıyor)" if k == "katkılı" else k for k in present], frameon=False,
          fontsize=8, loc="lower right")
titled(ax, "Ablasyon: her seferinde bir ön işleme adımı çıkarıldı",
       f"LightGBM, aynı ayarlar, 5 kat; referans log-RMSE {dec(ref_mean, 3)}\nÇubuklar: ± 2 standart hata")
save(fig, FIGURES / "sekil_ablasyon.png")
plt.close(fig)

# --- Öğrenme eğrisi -----------------------------------------------------------
lc = (pd.read_csv(TABLES / "e10_ogrenme_egrisi_katlar.csv") if ONLY
      else learning_curve(build_pipeline(model()), train, folds, LEARNING_FRACTIONS))
lc_summary = lc.groupby("oran").agg(n_egitim=("n_egitim", "mean"),
                                    egitim_rmse_log=("egitim_rmse_log", "mean"),
                                    egitim_ss=("egitim_rmse_log", "std"),
                                    dogrulama_rmse_log=("dogrulama_rmse_log", "mean"),
                                    dogrulama_ss=("dogrulama_rmse_log", "std")).reset_index()
lc_summary.to_csv(TABLES / "e10_ogrenme_egrisi.csv", index=False, encoding="utf-8-sig")
lc.to_csv(TABLES / "e10_ogrenme_egrisi_katlar.csv", index=False, encoding="utf-8-sig")


def curve_plot(x, s, xlabel, title, subtitle, path, xscale=None, xticks=None, mark=None):
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    for col, sd, c, label in [("egitim_rmse_log", "egitim_ss", BLUE, "Eğitim"),
                              ("dogrulama_rmse_log", "dogrulama_ss", ORANGE, "Doğrulama")]:
        ax.fill_between(x, s[col] - s[sd], s[col] + s[sd], color=c, alpha=0.18, lw=0)
        ax.plot(x, s[col], color=c, lw=2, marker="o", ms=5, mec="white", mew=1, label=label)
        ax.text(x.iloc[-1], s[col].iloc[-1], f"  {label} {dec(s[col].iloc[-1], 3)}", color=INK,
                fontsize=8, va="center")
    if xscale:
        ax.set_xscale(xscale)
    if xticks is not None:
        ax.set_xticks(xticks[0], xticks[1])
        ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    if mark is not None:
        ax.axvline(mark, color=INK2, lw=0.8, ls="--")
        ax.text(mark, ax.get_ylim()[1], " seçilen ayar", fontsize=7.5, color=INK2, va="top")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("log-RMSE (düşük daha iyi)")
    ax.yaxis.grid(True, color=GRID, lw=0.6)
    ax.set_axisbelow(True)
    ax.legend(frameon=False, fontsize=8, loc="center right")
    ax.margins(x=0.12)
    titled(ax, title, subtitle)
    save(fig, path)
    plt.close(fig)


curve_plot(lc_summary["n_egitim"], lc_summary, "Eğitimde kullanılan ilan sayısı (katın eğitim kısmının %10-%100'ü)",
           "Öğrenme eğrisi: LightGBM", "Çizgi: 5 katın ortalaması; bant: ± 1 standart sapma",
           FIGURES / "sekil_ogrenme_egrisi.png",
           xticks=(lc_summary["n_egitim"], [f"%{int(o * 100)}\n{num(n)}" for o, n in
                                            zip(lc_summary["oran"], lc_summary["n_egitim"])]))

# --- Doğrulama eğrisi ---------------------------------------------------------
param, values = COMPLEXITY
vc_rows = []
for v in ([] if ONLY else values):
    res = cross_validate(build_pipeline(model(**{param: v})), train, folds)
    vc_rows.append({"parametre": param, "deger": v, "egitim_rmse_log": res["egitim_rmse_log"].mean(),
                    "egitim_ss": res["egitim_rmse_log"].std(ddof=1), "dogrulama_rmse_log": res["rmse_log"].mean(),
                    "dogrulama_ss": res["rmse_log"].std(ddof=1)})
    print(f"{param}={v}: eğitim {vc_rows[-1]['egitim_rmse_log']:.4f}, doğrulama {vc_rows[-1]['dogrulama_rmse_log']:.4f}",
          flush=True)
vc = pd.read_csv(TABLES / "e11_dogrulama_egrisi.csv") if ONLY else pd.DataFrame(vc_rows)
vc.to_csv(TABLES / "e11_dogrulama_egrisi.csv", index=False, encoding="utf-8-sig")
curve_plot(vc["deger"], vc, f"{param} (yaprak sayısı, log ölçek)", "Doğrulama eğrisi: LightGBM ağaç karmaşıklığı",
           "Diğer ayarlar sabit; 5 katın ortalaması ± 1 standart sapma", FIGURES / "sekil_dogrulama_egrisi.png",
           xscale="log", xticks=(values, [str(v) for v in values]), mark=settings[param])

# --- Bulgu cümleleri ----------------------------------------------------------
by_verdict = {k: steps_df.loc[steps_df["karar"] == k, "adim"].tolist() for k in ["katkılı", "etkisiz", "zararlı"]}
top = steps_df.sort_values("fark", ascending=False).iloc[0]
full = lc_summary.iloc[-1]
gap = full["dogrulama_rmse_log"] - full["egitim_rmse_log"]
wide = lc.pivot(index="kat", columns="oran", values="dogrulama_rmse_log")
step_gain = wide[0.75] - wide[1.0]          # aynı katlarda eşleştirilmiş kazanç
last_gain, last_se = step_gain.mean(), step_gain.std(ddof=1) / np.sqrt(len(step_gain))
half_gain = (wide[0.5] - wide[1.0]).mean()  # verinin iki katına çıkması
simplest, most_complex = vc.iloc[0], vc.iloc[-1]
best = vc.loc[vc["dogrulama_rmse_log"].idxmin()]
chosen = vc.loc[vc["deger"] == settings[param]].iloc[0]
answers = {
    "EA1": ("Katkılı: " + (", ".join(by_verdict["katkılı"]) or "yok") + "; etkisiz: "
            + (", ".join(by_verdict["etkisiz"]) or "yok") + "; zararlı: " + (", ".join(by_verdict["zararlı"]) or "yok")
            + ". Eşik: eşleştirilmiş kat farkının 2 standart hatası."),
    "EA2": (f"En büyük katkı '{top['aciklama']}' değişikliğinde görülüyor: log-RMSE "
            f"{dec(ref_mean, 3)} → {dec(top['rmse_log'], 3)} (fark {dec(top['fark'], 4)} ± "
            f"{dec(top['fark_se'], 4)})."),
    "EA3": (f"Verinin tamamıyla eğitim hatası {dec(full['egitim_rmse_log'], 3)}, doğrulama hatası "
            f"{dec(full['dogrulama_rmse_log'], 3)}; fark {dec(gap, 3)}. "
            + ("Fark büyük: model eğitim verisine doğrulamadan çok daha iyi uyuyor, bu bir aşırı öğrenme işareti. "
               if gap > 0.1 else "Fark küçük; iki hata birbirine yakın. ")
            + (f"Ancak doğrulama eğrisi, karmaşıklığı azaltmanın doğrulama hatasını düşürmediğini gösteriyor "
               f"({param} {int(simplest['deger'])}: {dec(simplest['dogrulama_rmse_log'], 3)}; en iyi "
               f"{int(best['deger'])}: {dec(best['dogrulama_rmse_log'], 3)}); en karmaşık ayarda eğitim hatası "
               f"{dec(most_complex['egitim_rmse_log'], 3)} olurken doğrulama hatası "
               f"{dec(most_complex['dogrulama_rmse_log'], 3)} düzeyinde kalıyor. Yani aşırı öğrenme doğrulama "
               "başarısını pek bozmuyor. Bu, kalan hatanın model karmaşıklığından değil, büyük olasılıkla "
               "özelliklerde olmayan bilgiden (ör. fotoğraf, manzara, ilan metni) ve hedefteki gürültüden "
               "geldiğini düşündürüyor (bkz. VK06: aynı özelliklere farklı fiyat)."
               if gap > 0.1 and simplest["dogrulama_rmse_log"] > best["dogrulama_rmse_log"]
               and abs(most_complex["dogrulama_rmse_log"] - best["dogrulama_rmse_log"]) < 0.01 else "")).strip(),
    "EA4": (f"%75'ten %100'e geçişte doğrulama hatası {dec(last_gain, 4)} azalıyor; aynı katlarda "
            f"eşleştirilmiş standart hata {dec(last_se, 4)}, kazanç {int((step_gain > 0).sum())}/{len(step_gain)} katta "
            "görülüyor. "
            + (f"Eğri hâlâ iniyor: daha fazla veri yardım eder, ama kazanç küçük ve azalıyor (verinin yarısından "
               f"tamamına geçiş {dec(half_gain, 4)} kazandırdı)." if last_gain > 2 * last_se else
               "Son adımdaki kazanç gürültü düzeyinde: eğri düzleşiyor, daha fazla veri tek başına büyük kazanç "
               "getirmez.")),
    "EA5": (f"{param} {values[0]} iken ve {values[-1]} iken sırasıyla eğitim hatası "
            f"{dec(vc['egitim_rmse_log'].iloc[0], 3)} → {dec(vc['egitim_rmse_log'].iloc[-1], 3)}, doğrulama hatası "
            f"{dec(vc['dogrulama_rmse_log'].iloc[0], 3)} → {dec(vc['dogrulama_rmse_log'].iloc[-1], 3)}. En düşük "
            f"doğrulama hatası {param} = {int(best['deger'])} ile {dec(best['dogrulama_rmse_log'], 3)}; seçilen ayar "
            f"({settings[param]}) {dec(chosen['dogrulama_rmse_log'], 3)}. Fark "
            f"{dec(chosen['dogrulama_rmse_log'] - best['dogrulama_rmse_log'], 4)}; doğrulama eğrisi ayar seçmek için "
            "değil karmaşıklığın etkisini göstermek için çizildi."),
}
pd.DataFrame(list(answers.items()), columns=["id", "bulgu"]).to_csv(
    TABLES / "ea_bulgular.csv", index=False, encoding="utf-8-sig")
for qid, result in answers.items():
    print(f"\n{qid}: {result}")
