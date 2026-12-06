"""Proje genelinde kullanılan sabitler."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW_FILE = ROOT / "data" / "raw" / "istanbul_listings_2026-09-25.csv.gz"
PROCESSED = ROOT / "data" / "processed"
FIGURES = ROOT / "figures"
TABLES = ROOT / "tables"

SNAPSHOT_DATE = "2026-09-25"
SOURCE_URL = (
    "https://data.insideairbnb.com/turkey/marmara/istanbul/"
    "2026-09-25/data/listings.csv.gz"
)

RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5
TARGET = "liste_fiyati"  # indirim öncesi gecelik fiyat (TL)
GROUP = "host_id"

for _p in (PROCESSED, FIGURES, TABLES):
    _p.mkdir(parents=True, exist_ok=True)
