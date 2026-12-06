"""Adım 0: Ham veriyi Inside Airbnb'den bir kez indir ve SHA-256 ile doğrula.

Inside Airbnb verinin yeniden yayımlanmamasını istediği için ham veri bu repoda
yok. Bu betik dosyaları resmi adreslerinden indirir; dosya zaten varsa ve
özeti doğruysa yeniden indirmez. Son 12 aylık
dökümler sitede herkese açıktır; daha eskisi için Inside Airbnb'ye arşiv
talebi gerekir.
Kaynak: Inside Airbnb, İstanbul, 25 Eylül 2026 (CC BY 4.0), https://insideairbnb.com/get-the-data/
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
BASE = "https://data.insideairbnb.com/turkey/marmara/istanbul/2026-09-25"
FILES = [
    # (yerel ad, adres, SHA-256, özet tutmazsa durdur mu)
    ("istanbul_listings_2026-09-25.csv.gz", f"{BASE}/data/listings.csv.gz",
     "31f2e0429015e9111e06360f0124e2b4c6b1f24ac0d1b702290f4572e4bb8d21", True),
    ("istanbul_neighbourhoods_2026-09-25.geojson", f"{BASE}/visualisations/neighbourhoods.geojson",
     "cb68bf9ba8b694945fce0fa182ecc342ba00975948750450eaf22827a04b84bb", True),
    # Veri sözlüğü canlı bir Google tablosu; içerik değişebilir, bu yüzden yalnızca uyarı verilir.
    ("inside_airbnb_data_dictionary_v4.3.csv",
     "https://docs.google.com/spreadsheets/d/1iWCNJcSutYqpULSQHlNyGInUvHg2BoUGoNRIGa6Szc4/export?format=csv",
     "c0e01564c33e488e9076415138fc001059f8d2d507fdeb2511c1958ee0a122e1", False),
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    RAW.mkdir(parents=True, exist_ok=True)
    failed = False
    for name, url, expected, strict in FILES:
        path = RAW / name
        if path.exists() and sha256(path) == expected:
            print(f"var, doğru: {name}")
            continue
        print(f"indiriliyor: {name}")
        request = urllib.request.Request(url, headers={"User-Agent": "istanbul-airbnb-fiyat"})
        with urllib.request.urlopen(request, timeout=120) as response:
            path.write_bytes(response.read())
        actual = sha256(path)
        if actual == expected:
            print(f"  doğrulandı: {actual}")
        elif strict:
            print(f"  HATA: özet tutmuyor ({actual}); dosya farklı bir döküm olabilir.")
            failed = True
        else:
            print(f"  uyarı: özet farklı ({actual}); sözlük güncellenmiş olabilir.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
