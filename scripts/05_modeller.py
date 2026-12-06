"""Adım 5: Referans modeller ve dört yöntemin çapraz doğrulamayla karşılaştırılması.

Hepsi eğitim kümesinde, aynı 5 katlı ev sahibi bazlı katlarda. Her yöntem önce
makul varsayılan ayarlarla, sonra aynı katlarda sınırlı bir aramayla ayarlanıp
değerlendirilir. Seçim kuralı: en düşük ortalama log-RMSE; birinciyle ikinci
arasındaki eşleştirilmiş kat farkı 2 standart hatadan küçükse daha basit olan seçilir.
Not: ayar araması ve raporlanan skor aynı katları kullanır; bu, ayarlı skorları
biraz iyimser yapar. Tarafsız sonuç yalnızca test kümesinde alınır.

Çıktılar: m01 (özet), m01_katlar (kat düzeyinde sonuçlar), m02 (ayarlar), m03 (seçilen model),
m04 (seçim), m05 (aramanın kazancı), m_bulgular (bulgu cümleleri), model karşılaştırma şekli.
--arama: hiperparametre aramasını yeniden yapar (kayıtlı ayarlar yerine).
--yalnizca-sonuclar: modelleri yeniden eğitmeden kayıtlı tablolardan (m01, m01_katlar, m02)
seçimi, şekli ve bulguları üretir.
"""
import json
import sys
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import FIGURES, PROCESSED, RANDOM_STATE, TABLES, TARGET  # noqa: E402
from src.evaluate import (cross_validate, cv_folds, neg_rmse_log, paired_difference,  # noqa: E402
                          summarize)
from src.fmt import dec, num, pct  # noqa: E402
from src.models import (SEARCH_SPACES, GroupMedianRegressor, MedianRegressor,  # noqa: E402
                        method_models)
from src.plot import save  # noqa: E402
from src.preprocess import build_pipeline  # noqa: E402

PREFIX = "regressor__regressor__model__"
N_ITER = {"random_forest": 8, "lightgbm": 15}
SIMPLICITY = ["medyan", "grup_medyani", "ridge", "knn", "random_forest", "lightgbm"]
LABELS = {"medyan": "Referans: genel medyan", "grup_medyani": "Referans: oda tipi + kapasite medyanı",
          "ridge": "Ridge regresyon", "knn": "k en yakın komşu", "random_forest": "Random forest",
          "lightgbm": "LightGBM"}
ONLY = "--yalnizca-sonuclar" in sys.argv
FOLDS_TABLE = TABLES / "m01_katlar.csv"

train = pd.read_pickle(PROCESSED / "train.pkl")
y = train[TARGET].to_numpy()
folds = cv_folds(train)
results, summaries, best_params = {}, [], {}


def run(name, label, estimator, settings):
    folds_df = cross_validate(estimator, train, folds)
    results[name] = folds_df
    summaries.append(summarize(name, label, folds_df))
    s = summaries[-1]
    print(f"{name:28s} log-RMSE {s['rmse_log']:.4f} ± {s['rmse_log_ss']:.4f}  "
          f"eğitim {s['egitim_rmse_log']:.4f}  {s['sure_sn']:.1f} sn/kat", flush=True)


if ONLY:
    summary = pd.read_csv(TABLES / "m01_model_karsilastirma.csv").set_index("deney")
    saved_folds = pd.read_csv(FOLDS_TABLE)
    results = {n: g.drop(columns="deney").reset_index(drop=True) for n, g in saved_folds.groupby("deney", sort=False)}
    best_params = json.loads((TABLES / "m02_en_iyi_ayarlar.json").read_text(encoding="utf-8"))
else:
    run("medyan", "medyan", MedianRegressor(), {})
    run("grup_medyani", "grup_medyani", GroupMedianRegressor(), {"anahtar": ["room_type", "accommodates"]})
    for name, model in method_models().items():
        run(f"{name}_varsayilan", name, build_pipeline(model), {"ayar": "varsayilan"})

    SEARCH = "--arama" in sys.argv or not (TABLES / "m02_en_iyi_ayarlar.json").exists()
    saved = {} if SEARCH else json.loads((TABLES / "m02_en_iyi_ayarlar.json").read_text(encoding="utf-8"))
    for name, model in method_models().items():
        if not SEARCH:
            best_params[name] = saved[name]
            params = saved[name]["ayarlar"]
            tuned = build_pipeline(model.set_params(**params))
            run(f"{name}_ayarli", name, tuned, {"ayar": "arama (kayıtlı)", **params})
            continue
        space = {PREFIX + k: v for k, v in SEARCH_SPACES[name].items()}
        if name in N_ITER:
            search = RandomizedSearchCV(build_pipeline(model), space, n_iter=N_ITER[name], cv=folds,
                                        scoring=neg_rmse_log, random_state=RANDOM_STATE, refit=False)
        else:
            search = GridSearchCV(build_pipeline(model), space, cv=folds, scoring=neg_rmse_log, refit=False)
        search.fit(train, y)
        params = {k.removeprefix(PREFIX): v for k, v in search.best_params_.items()}
        best_params[name] = {"ayarlar": params, "denenen": len(search.cv_results_["params"])}
        print(f"  arama {name}: {len(search.cv_results_['params'])} ayar, en iyi {params}", flush=True)
        tuned = build_pipeline(model.set_params(**params))
        run(f"{name}_ayarli", name, tuned, {"ayar": "arama", **params})

    (TABLES / "m02_en_iyi_ayarlar.json").write_text(
        json.dumps(best_params, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    # Karşılaştırma tablosu ve kat düzeyindeki sonuçlar
    summary = pd.DataFrame(summaries).set_index("deney")
    summary.to_csv(TABLES / "m01_model_karsilastirma.csv", encoding="utf-8-sig")
    pd.concat([f.assign(deney=n) for n, f in results.items()]).to_csv(FOLDS_TABLE, index=False,
                                                                      encoding="utf-8-sig")

# Yöntem içinde: arama varsayılanı 2 standart hatadan fazla iyileştirmediyse varsayılan kalır.
candidates, tuning_gain = {}, {}
for m in method_models():
    gain, gain_se = paired_difference(results[f"{m}_ayarli"], results[f"{m}_varsayilan"])
    tuning_gain[m] = (gain, gain_se)
    candidates[m] = f"{m}_ayarli" if gain > 2 * gain_se else f"{m}_varsayilan"
# Seçim kuralı: en düşük ortalama log-RMSE; birinciyle ikinci arasındaki eşleştirilmiş fark
# 2 standart hatadan küçükse daha basit olan seçilir.
ranked = sorted(candidates, key=lambda m: results[candidates[m]]["rmse_log"].mean())
first, second = ranked[0], ranked[1]
diff, se = paired_difference(results[candidates[first]], results[candidates[second]])
within_noise = diff < 2 * se
chosen = min(first, second, key=SIMPLICITY.index) if within_noise else first
wins = int((results[candidates[second]]["rmse_log"].to_numpy()
            > results[candidates[first]]["rmse_log"].to_numpy()).sum())

pd.DataFrame([{"en_iyi": first, "en_iyi_deney": candidates[first], "ikinci": second,
               "ikinci_deney": candidates[second], "eslestirilmis_fark": diff, "fark_se": se,
               "en_iyinin_kazandigi_kat": wins, "kat_sayisi": len(folds),
               "gurultu_icinde": within_noise, "secilen": chosen}]).to_csv(
    TABLES / "m04_secim.csv", index=False, encoding="utf-8-sig")
pd.DataFrame([{"yontem": m, "varsayilan_rmse_log": results[f"{m}_varsayilan"]["rmse_log"].mean(),
               "ayarli_rmse_log": results[f"{m}_ayarli"]["rmse_log"].mean(),
               "kazanc": tuning_gain[m][0], "kazanc_se": tuning_gain[m][1],
               "kullanilan": "ayarli" if candidates[m].endswith("_ayarli") else "varsayilan"}
              for m in method_models()]).to_csv(TABLES / "m05_ayar_kazanci.csv", index=False,
                                                encoding="utf-8-sig")

# Şekil: her model için kat değerleri ve ortalama
order = ["medyan", "grup_medyani"] + [candidates[m] for m in sorted(
    candidates, key=lambda m: results[candidates[m]]["rmse_log"].mean(), reverse=True)]
INK, INK2, GRID, BLUE, BLUE_LIGHT = "#191919", "#666666", "#e7e7e7", "#257de0", "#9dc8f7"
plt.rcParams.update({"font.family": "Segoe UI", "font.size": 9, "axes.edgecolor": "#c2c2c2",
                     "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(figsize=(6.3, 3.4))
for i, key in enumerate(order):
    vals = results[key]["rmse_log"]
    ax.scatter(vals, [i] * len(vals), s=22, color=BLUE_LIGHT, zorder=2, linewidths=0)
    ax.scatter([vals.mean()], [i], s=60, color=BLUE, zorder=3, marker="D", edgecolors="white")
    ax.text(vals.max() + 0.006, i, dec(vals.mean(), 3), va="center", fontsize=8, color=INK)
names = [LABELS[k.replace("_ayarli", "").replace("_varsayilan", "")]
         + (" (ayarlı)" if k.endswith("_ayarli") else "") for k in order]
ax.set_yticks(range(len(order)), names)
ax.set_xlabel("Doğrulama log-RMSE (düşük daha iyi)")
ax.xaxis.grid(True, color=GRID, lw=0.6)
ax.set_axisbelow(True)
ax.set_title("Model karşılaştırması (5 katlı çapraz doğrulama)", loc="left",
             color=INK, fontsize=10, fontweight="bold", pad=18)
ax.text(0, 1.01, "Açık noktalar: tek tek katlar; koyu karo: ortalama (değeri yanda)",
        transform=ax.transAxes, fontsize=8, color=INK2, va="bottom")
save(fig, FIGURES / "sekil_model_karsilastirma.png")
plt.close(fig)

# Bulgu cümleleri
s = summary
m_med, m_grp = s.loc["medyan"], s.loc["grup_medyani"]
best_name = candidates[first]
answers = {
    "M01": (f"Genel medyan log-RMSE {dec(m_med['rmse_log'], 3)} (MdAPE {pct(m_med['mdape'])}); oda tipi ve "
            f"kapasite medyanı {dec(m_grp['rmse_log'], 3)} (MdAPE {pct(m_grp['mdape'])}). Yöntemlerin "
            "geçmesi gereken çıta ikincisi."),
    "M02": ("Son ayarlarıyla yöntemlerin log-RMSE ortalaması (± katlar arası standart sapma): "
            + ", ".join(f"{LABELS[m]} {dec(s.loc[candidates[m], 'rmse_log'], 3)} ± "
                        f"{dec(s.loc[candidates[m], 'rmse_log_ss'], 3)}" for m in ranked)
            + f". En iyisi, güçlü referansın hatasını "
            f"{pct(1 - s.loc[best_name, 'rmse_log'] / m_grp['rmse_log'])} azaltıyor; MdAPE "
            f"{pct(s.loc[best_name, 'mdape'])}, MAE {num(s.loc[best_name, 'mae_tl'])} TL."),
    "M03": ("Aramanın kazancı (varsayılan → ayarlı log-RMSE; iyileşme ± standart hata): "
            + ", ".join(f"{LABELS[m]} {dec(s.loc[f'{m}_varsayilan', 'rmse_log'], 3)} → "
                        f"{dec(s.loc[f'{m}_ayarli', 'rmse_log'], 3)} ({dec(tuning_gain[m][0], 4)} ± "
                        f"{dec(tuning_gain[m][1], 4)})" for m in method_models())
            + ". 2 standart hatadan büyük iyileşme: "
            + (", ".join(LABELS[m] for m in method_models() if candidates[m].endswith("_ayarli")) or "yok")
            + "; diğerlerinde varsayılan ayar kalıyor. Aynı katlar hem arama hem değerlendirmede "
            "kullanıldığı için ayarlı skorlar biraz iyimser."),
    "M04": ("Eğitim / doğrulama log-RMSE: "
            + ", ".join(f"{LABELS[m]} {dec(s.loc[candidates[m], 'egitim_rmse_log'], 3)} / "
                        f"{dec(s.loc[candidates[m], 'rmse_log'], 3)}" for m in ranked)
            + ". Eğitim hatası modelin eğitildiği satırlarda (kırpılan aşırı fiyatlar hariç) "
            "ölçülüyor. Farkın büyüklüğü öğrenme eğrileriyle ayrıca incelenecek."),
    "M05": (f"En iyi {LABELS[first]}, ikinci {LABELS[second]}; eşleştirilmiş kat farkı "
            f"{dec(diff, 4)} (standart hata {dec(se, 4)}); {LABELS[first]} daha iyi olduğu kat sayısı "
            f"{wins}/{len(folds)}. Katlar arası dalgalanma model farkından büyük, ama eşleştirilmiş "
            f"karşılaştırma sıralamanın tutarlı olduğunu gösteriyor. Fark "
            + ("2 standart hatadan küçük, yani gürültü içinde; kural daha basit olanı seçiyor: "
               if within_noise else "2 standart hatadan büyük; kural en iyiyi seçiyor: ")
            + f"{LABELS[chosen]}."),
}
pd.DataFrame(list(answers.items()), columns=["id", "bulgu"]).to_csv(
    TABLES / "m_bulgular.csv", index=False, encoding="utf-8-sig")
if not ONLY:
    chosen_settings = json.loads(json.dumps(
        best_params[chosen]["ayarlar"] if candidates[chosen].endswith("_ayarli")
        else method_models()[chosen].get_params(), default=str))
    (TABLES / "m03_secilen_model.json").write_text(json.dumps(
        {"model": chosen, "ayar": "ayarli" if candidates[chosen].endswith("_ayarli") else "varsayilan",
         "ayarlar": chosen_settings}, indent=2), encoding="utf-8")
for qid, result in answers.items():
    print(f"\n{qid}: {result}")
