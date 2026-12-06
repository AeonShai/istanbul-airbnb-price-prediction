"""Adım 7: Seçilen modeli test kümesinde BİR KEZ değerlendir.

Test kümesi yalnızca bir kez açılır: tables/t00_test_kilidi.json varsa betik test kümesine
dokunmadan durur. Yoksa seçilen model (tables/m03_secilen_model.json) bütün eğitim kümesiyle
eğitilir, test metrikleri hesaplanır ve hemen ardından bu dosya açılış zamanı ve metriklerle yazılır.
Tahminler satır düzeyinde olduğu için repoya girmez: data/processed/h01_test_tahminleri.pkl.
Hata analizi bu dosyadan scripts/08_hata_analizi.py ile yapılır (tekrar çalıştırılabilir).

--prova: test yerine eğitimin ilk doğrulama katını kullanır; test kümesi okunmaz, açılış dosyası
yazılmaz, çıktılar geçici klasöre gider. Gerçek çalıştırmadan önce kodun hatasız olduğunu görmek içindir.
"""
import argparse
import json
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from lightgbm import LGBMRegressor

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES, TARGET  # noqa: E402
from src.evaluate import cv_folds, metrics  # noqa: E402
from src.fmt import dec, num, pct  # noqa: E402
from src.models import GroupMedianRegressor, MedianRegressor  # noqa: E402
from src.preprocess import build_pipeline  # noqa: E402

LOCK = TABLES / "t00_test_kilidi.json"

parser = argparse.ArgumentParser()
parser.add_argument("--prova", action="store_true", help="test yerine eğitimin bir katı; test kümesi okunmaz")
args = parser.parse_args()

if not args.prova and LOCK.exists():
    opened = json.loads(LOCK.read_text(encoding="utf-8")).get("acilis", "?")
    sys.exit(f"Test kümesi zaten bir kez açıldı ({opened}); ikinci ölçüm yapılmaz. "
             f"Sonuçlar tables/t01_test_sonuclari.csv içinde; hata analizi için scripts/08_hata_analizi.py.")

selection = json.loads((TABLES / "m03_secilen_model.json").read_text(encoding="utf-8"))
train = pd.read_pickle(PROCESSED / "train.pkl")
if args.prova:
    fit_idx, val_idx = cv_folds(train)[0]
    fit_df, eval_df = train.iloc[fit_idx], train.iloc[val_idx]
    out_dir = Path(tempfile.mkdtemp(prefix="test_prova_"))
    print(f"PROVA: test yerine eğitimin 1. katı ({len(eval_df)} satır); çıktılar {out_dir}")
else:
    fit_df, eval_df = train, pd.read_pickle(PROCESSED / "test.pkl")
    out_dir = None

model = build_pipeline(LGBMRegressor(**selection["ayarlar"])).fit(fit_df, fit_df[TARGET])
pred = model.predict(eval_df)
result = metrics(eval_df[TARGET], pred)
if not args.prova:  # test bu satırdan sonra açılmış sayılır
    record = {"acilis": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
              "model": selection["model"], "metrikler": result}
    LOCK.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Test kümesi açıldı: {record['acilis']} ({LOCK.name} yazıldı)")

rows = [{"model": "LightGBM (seçilen)", **result}]
for name, baseline in [("Referans: genel medyan", MedianRegressor()),
                       ("Referans: oda tipi + kapasite medyanı", GroupMedianRegressor())]:
    rows.append({"model": name, **metrics(eval_df[TARGET], baseline.fit(fit_df, fit_df[TARGET]).predict(eval_df))})
cv = pd.read_csv(TABLES / "m01_model_karsilastirma.csv").set_index("deney")
cv_row = cv.loc[f"lightgbm_{selection['ayar']}"]
results = pd.DataFrame(rows)
results["cv_tahmini_rmse_log"] = [cv_row["rmse_log"], cv.loc["medyan", "rmse_log"], cv.loc["grup_medyani", "rmse_log"]]

predictions = eval_df.copy()
predictions["tahmin"] = pred
target_dir = out_dir or TABLES
pred_path = (out_dir / "h01_tahminler.pkl") if out_dir else (PROCESSED / "h01_test_tahminleri.pkl")
predictions.to_pickle(pred_path)
results.to_csv(target_dir / "t01_test_sonuclari.csv", index=False, encoding="utf-8-sig")

print(results.round(4).to_string(index=False))
print(f"\n{'Prova' if args.prova else 'Test'}: log-RMSE {dec(result['rmse_log'], 3)} (çapraz doğrulama tahmini "
      f"{dec(cv_row['rmse_log'], 3)}), MdAPE {pct(result['mdape'])}, MAE {num(result['mae_tl'])} TL, "
      f"R² (log) {dec(result['r2_log'], 3)}")
print(f"tahminler: {pred_path}")
