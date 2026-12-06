"""İstanbul Airbnb ilanlarında gecelik liste fiyatı tahmini: bütün çalışmayı baştan sona çalıştırır.

VERİ (teslime eklenmedi; bu betik kaynağından indirir)
  Veri seti : Inside Airbnb, İstanbul, 25 Eylül 2026 dökümü (CC BY 4.0)
  Sayfa     : https://insideairbnb.com/get-the-data/
  Dosya     : https://data.insideairbnb.com/turkey/marmara/istanbul/2026-09-25/data/listings.csv.gz
  Nasıl     : 1) scripts/00_veri_indir.py dosyayı data/raw/ altına indirir ve SHA-256 özetiyle doğrular.
              2) src/data.py load_raw() dosyayı pandas.read_csv ile okur (aşağıda ilk adımda gösteriliyor).

RASTGELELİK: src/config.py RANDOM_STATE = 42. Bölme (GroupShuffleSplit), çapraz doğrulama katları
  (GroupKFold, rastgelelik yok), modeller, rastgele arama, öğrenme eğrisi alt örnekleri, permütasyon
  önemi ve bootstrap bu tohumu kullanır.

KULLANIM
  python -m venv .venv
  .venv/Scripts/pip install -r requirements.txt     (Linux/macOS: .venv/bin/pip)
  .venv/Scripts/python calistir.py                  (yaklaşık 30-40 dakika; ilk çalıştırmada internet gerekir)

Adımlar sırayla scripts/ altındaki betiklerdir; her biri tablolarını tables/, şekillerini figures/ altına
yazar. Test kümesi 07. adımda yalnızca bir kez açılır: tables/t00_test_kilidi.json varsa 07 atlanır ve
08 kaydedilmiş test tahminlerini kullanır. En sonda testler (pytest) çalışır.
"""
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
for stream in (sys.stdout, sys.stderr):  # Windows konsolunda ve dosyaya yönlendirmede Türkçe karakterler
    if hasattr(stream, "reconfigure"):
        stream.reconfigure(encoding="utf-8")
PY = sys.executable
ENV = {"PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"}


def run(args, label):
    print(f"\n=== {label}", flush=True)
    start = time.time()
    result = subprocess.run([PY, *args], cwd=ROOT, env={**os.environ, **ENV})
    if result.returncode != 0:
        sys.exit(f"HATA: {label} başarısız (çıkış kodu {result.returncode})")
    print(f"--- {label}: {time.time() - start:.0f} sn", flush=True)


# --- 0. Veri: nereden ve nasıl okunuyor --------------------------------------------------------
run(["scripts/00_veri_indir.py"], "0. Veriyi Inside Airbnb'den indir ve SHA-256 ile doğrula")

from src.config import RAW_FILE  # noqa: E402  (data/raw/istanbul_listings_2026-09-25.csv.gz)
from src.data import load_raw  # noqa: E402  (pd.read_csv(RAW_FILE, low_memory=False))

raw = load_raw()
print(f"Ham veri okundu: {RAW_FILE.relative_to(ROOT).as_posix()} -> {raw.shape[0]} satır, {raw.shape[1]} sütun")
print(raw[["id", "name", "room_type", "accommodates", "neighbourhood_cleansed"]].head(3).to_string(index=False))
del raw

# --- 1-8. Analiz adımları ----------------------------------------------------------------------
lock = ROOT / "tables" / "t00_test_kilidi.json"
steps = [
    (["scripts/01_veri_ve_bolme.py"], "1. Kapsam, hedef ve ev sahibine göre eğitim/test bölmesi"),
    (["scripts/03_veri_kalitesi.py"], "3. Veri kalitesi soruları"),
    (["scripts/04_eda.py"], "4. Keşifsel veri analizi"),
    (["scripts/05_modeller.py"], "5. Referanslar, dört yöntem, hiperparametreler ve model seçimi"),
    (["scripts/06_ek_analizler.py"], "6. Ablasyon, öğrenme eğrisi, doğrulama eğrisi ve permütasyon önemi"),
    (["scripts/07_test_degerlendirme.py"], "7. Seçilen modelin test kümesinde bir kez değerlendirilmesi"),
    (["scripts/08_hata_analizi.py"], "8. Test tahminlerinde hata analizi ve güven aralığı"),
]
if lock.exists():
    print("Not: test kümesi zaten bir kez açıldı (tables/t00_test_kilidi.json); 07 atlanır, "
          "08 kaydedilmiş test tahminlerini kullanır.")
    steps = [s for s in steps if not s[0][0].startswith("scripts/07_")]
    if not (ROOT / "data" / "processed" / "h01_test_tahminleri.pkl").exists():
        print("Not: kaydedilmiş test tahminleri bu bilgisayarda yok; 08 de atlanır, "
              "test sonuçları tables/ altındaki kayıtlı tablolardır.")
        steps = [s for s in steps if not s[0][0].startswith("scripts/08_")]
for args, label in steps:
    run(args, label)

run(["-m", "pytest", "-q", "-p", "no:cacheprovider"], "Testler (ev sahibi bazlı bölme ve sızıntı)")
print("\nBitti. Tablolar: tables/, şekiller: figures/")
