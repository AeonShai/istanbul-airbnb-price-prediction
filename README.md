# İstanbul Airbnb Gecelik Fiyat Tahmini

Bireysel makine öğrenmesi projesi. İstanbul'daki Airbnb ilanlarının indirim öncesi gecelik liste
fiyatını (TL) ilan özelliklerinden tahmin eden bir regresyon çalışması. Dört yöntem (Ridge, k en yakın
komşu, random forest, LightGBM) iki referans modelle, ev sahibi bazlı 5 katlı çapraz doğrulamada
(GroupKFold) karşılaştırılır; seçilen model (LightGBM) ev sahibi bazında ayrılmış test kümesinde bir kez
ölçülür. Rastgelelik tohumu `RANDOM_STATE = 42` (`src/config.py`).

## Veri

- Kaynak: [Inside Airbnb](https://insideairbnb.com/get-the-data/), İstanbul, 25 Eylül 2026 dökümü
  (`listings.csv.gz`, ilçe sınırları ve veri sözlüğü). Veri
  [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisanslıdır.
- **Ham veri bu repoda yok.** `scripts/00_veri_indir.py` dosyaları resmi adresinden bir kez indirir ve
  SHA-256 özetiyle doğrular. Eğitim/test ayrımı `data/split_ids.csv` dosyasındadır (ilan kimliği ve küme).

## Çalıştırma

```bash
python -m venv .venv
.venv/Scripts/pip install -r requirements.txt   # Linux/macOS: .venv/bin/pip
.venv/Scripts/python calistir.py
```

`calistir.py` verinin nereden ve nasıl okunduğunu en başta gösterir, sonra adımları sırayla çalıştırır ve
en sonda testleri (`pytest`) çalıştırır. `tables/t00_test_kilidi.json` varsa test kümesi zaten açılmıştır
ve 07 atlanır.

| Betik | Ne yapar |
|---|---|
| `00_veri_indir.py` | Ham veriyi indirir ve SHA-256 ile doğrular |
| `01_veri_ve_bolme.py` | Kapsamı ve hedefi belirler, ev sahibi bazında eğitim/test bölmesi, değişken tablosu |
| `03_veri_kalitesi.py` | Veri kalitesi soruları (eksiklik, geçerlilik, tutarlılık, uç fiyatlar) |
| `04_eda.py` | Keşifsel analiz (yalnızca eğitim): harita, ilçe, korelasyon, çarpıklık, aykırı değer, Cramér's V |
| `05_modeller.py` | Referanslar, dört yöntem, hiperparametreler ve model seçimi (`--arama`: aramayı yeniden yapar) |
| `06_ek_analizler.py` | Ablasyon, öğrenme ve doğrulama eğrisi, permütasyon önemi (`--yalnizca-sonuclar`, `--yalnizca-onem`) |
| `07_test_degerlendirme.py` | Seçilen modeli test kümesinde bir kez ölçer; ikinci çalıştırmayı reddeder |
| `08_hata_analizi.py` | Kaydedilmiş test tahminlerinde hata analizi, bootstrap güven aralığı, artıklar |

Bulgu cümleleri `tables/*_bulgular.csv` dosyalarına yazılır (`vk_`, `e_`, `m_`, `ea_`, `h_`).

## Klasörler

| Klasör | İçerik |
|---|---|
| `src/` | Ortak kod: ayarlar, veri okuma, ön işleme, modeller, değerlendirme |
| `src/sutunlar.tsv` | Sütun kaydı: her sütunun varlığı, rolü ve türü; kod sütunları buradan okur |
| `scripts/` | Numaralı analiz adımları |
| `tests/` | Ev sahibi bazlı bölme ve sızıntı testleri |
| `data/` | `split_ids.csv`; ham ve işlenmiş veri yalnızca yerelde (`data/raw/`, `data/processed/`) |
| `tables/`, `figures/` | Betiklerin ürettiği tablolar ve şekiller |

## Lisans

Kod [MIT](LICENSE) lisanslıdır. Veri bu repoda yoktur; Inside Airbnb verisi
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) lisanslıdır ve kaynağından indirilir.
Şekiller Inside Airbnb verisinden üretilmiştir ve kaynak satırı taşır.

Veri seti atfı:

> Inside Airbnb. (2026). *Istanbul Airbnb listings data, September 2026* [Data set].
> Housing Justice Data Lab. https://insideairbnb.com/get-the-data/

This research benefited from publicly available data collected, processed and maintained by
Inside Airbnb, an independent project of Housing Justice Data Lab.
