# bist-hurst-regime (Türkçe)

[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB)](pyproject.toml)
[![License: MIT](https://img.shields.io/badge/license-MIT-22C58B)](LICENSE)
[![Doğrulama](https://img.shields.io/badge/do%C4%9Frulama-Davies--Harte%20MC%20PASS-E59A2B)](docs/validation.md)
[![CI](https://github.com/nesthelightbringer/bist-hurst-regime/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/nesthelightbringer/bist-hurst-regime/actions/workflows/ci.yml)

> **BIST100** hisseleri ve **VİOP** tek hisse vadeli kontratları için istatistiksel olarak kalibre edilmiş Hurst üssü rejim tespit motoru — **DFA-1**, **Anis–Lloyd R/S**, **GHE**, **Lo modified R/S**, **GPH & Local Whittle**, **Wild bootstrap**, **Benjamini–Hochberg FDR**, **durumsuz Schmitt histerezis** ve sıfır-build yerel **Obsidian Desk** arayüzü.

[English README](README.md) · [Metodoloji](docs/methodology.md) · [Doğrulama Tabloları](docs/validation.md) · [VİOP Rehberi](docs/viop.md) · [Güvenlik](SECURITY.md)

> ⚠️ **Yasal Uyarı (SPK):** Bu yazılım yalnızca kantitatif araştırma ve eğitim amaçlıdır; Sermaye Piyasası Kurulu (SPK) mevzuatı kapsamında yatırım danışmanlığı veya yatırım tavsiyesi niteliği taşımaz. Yahoo Finance verileri resmî değildir ve yeniden dağıtılmaz.

<p align="center">
  <img src="docs/screenshots/eqs-screener.png" alt="Obsidian Desk — EQS Screener ve Split Inspector: %95 CI bıyık grafikleri, uPlot rolling H*(t) Schmitt histerezis ve DFA-1 log-log fit" width="100%">
</p>
<p align="center">
  <sub>Anlık görüntü: Resmî BIST100 (XU100), D/W, bar tarihi 2026-12-18 · Inspector: GLYHO (W) · Yahoo Finance verisi (resmî değil) · Yatırım tavsiyesi değildir</sub>
</p>

---

## Neden Bu Kütüphane?

Klasik R/S analizinin kısa pencerelerde ($N=125$, `ddof=1`) ve sabit `0.40 / 0.60` eşikleriyle uygulanması ciddi küçük örneklem sapması üretir: aynı `2026-12-18` tarihli resmî `XU100` günlük kesitinde naif R/S ortalaması **`H = 0.590`** çıkar ve BIST100'ün **%44'ünü** (`THYAO: 0.628`, `AKBNK: 0.667` dahil) yanlışlıkla *"Strong Trend"* ilan eder.

`bist-hurst-regime` bu sorunları kökten çözer:

- **Altı saf-NumPy tahminleyici** (`scipy` bağımlılığı yok):
  - **Birincil:** İleri + geri segmentasyonlu vektörize **DFA-1** (en güncel barlar asla atılmaz).
  - **İkincil:** Popülasyon standart sapması (`ddof=0`) ve tam analitik $E[(R/S)_n]$ düzeltmeli **Anis–Lloyd (1976) R/S**.
  - **Teşhis:** Enflasyonist nominal drift'ten arındırılmış profilde **Genelleştirilmiş Hurst Üssü (GHE, $q=1,2$)**.
  - **Kısa/Uzun Bellek Ayrımı (`v0.2.0`):** AR(1) kısa menzilli otokorelasyonu gerçek uzun bellekten ayırmak için **Lo (1991) modified R/S** (Bartlett çekirdeği + Andrews AR(1) gecikmesi + çift Jacobi theta CDF), **GPH log-periodogram** ve **Robinson (1995) Local Whittle** yarı-parametrik tahminleyicileri.
- **VİOP tek hisse vadeli kontratları (`v0.2.0`, BYOD CSV):** Çoklu kontrat / klasör CSV yükleyici, geriye düzeltmeli sürekli kontrat roll motoru (`days_before_expiry` ve `volume_oi_crossover`, `ratio` vs. `difference` düzeltmesi), vade/çakışma/likidite/roll-sıçraması DQ kapısı ve eşli dairesel blok bootstrap ile **spot–vadeli $\Delta \hat{H}^*$ ayrışması** ([docs/viop.md](docs/viop.md)).
- **Sonlu örneklem kalibrasyonu & çoklu test kontrolü:**
  - Ön-hesaplanmış deterministik **Gauss null tablosu** ($\hat{H}^*$, $z$-skoru, %95 güven aralığı).
  - BIST'e özgü volatilite kümelenmesini ve kalın kuyrukları koruyan hisse bazlı **Wild (işaret çevirme) bootstrap** testi.
  - Tarama geneli **Benjamini–Hochberg FDR** ($q = 0.10$).
- **Durumsuz Schmitt-tetikleyici histerezis:** Son kapanmış BIST barları (`Europe/Istanbul`, `18:15` kapanış eşiği) üzerinde deterministik tekrar oynatma; whipsaw ve durum dosyası kayması yok.
- **Resmî BIST100 evreni (`XU100`, `XU050`, `XU030`):** Doğrudan Borsa İstanbul resmî endeks bileşen listesinden, resmî ana/alt sektör kodları (`XUSIN`, `XUMAL`, `XUHIZ`, `XUTEK`, `XBANK`, `XHOLD`, …), çeyreklik dönem geçişlerinde veya 30 günde bir otomatik bileşen güncellemesi (git ve wheel kurulumlarında yerel önbellekle; `bist-hurst universe update` ile anında güncelleme, `--no-universe-update` ile devre dışı bırakma) ve >100 gün bayatlık uyarısı ile.
- **BIST Veri Kalitesi (DQ) kapısı & klon koruması:** Kapanmamış barları eler, bayat veriyi ve olası düzeltilmemiş sermaye artırımlarını (Mart 2020 `±%20 → ±%10` marj değişimini dikkate alarak) işaretler; özdeş kapanış serisi yakalarsa `DataIntegrityError` fırlatır.

> **Gerçekçi Beklenti:** $N=250$ günlük getiride DFA-1'in null standart hatası $\sigma_0 \approx 0.079$'dur. `2026-12-18` resmî `XU100` günlük taramasında **94/100** hisse (`THYAO` ve `ASELS` dahil) `NO_MEMORY`, `2` hisse `ANTI_PERSISTENT` çıkmış, `4` hisse ise DQ kapısında karantinaya alınmıştır (`INSUFFICIENT`). **İstatistiksel olarak dürüst sonuç budur.**

---

## Kurulum & Hızlı Başlangıç

```bash
git clone https://github.com/nesthelightbringer/bist-hurst-regime.git
cd bist-hurst-regime
pip install -e ".[all]"
```

```bash
# Resmî XU100 / XU050 / XU030 bütünlüğünü doğrula (--json ile makine çıktısı)
bist-hurst universe check

# Resmî bileşen listesini Borsa İstanbul'dan manuel güncelle (git ve wheel kurulumlarında çalışır)
bist-hurst universe update

# Sentetik Davies-Harte Monte Carlo doğrulama paketini çalıştır (çevrimdışı)
bist-hurst validate --quick

# Kısa vs. uzun bellek doğrulama paketini çalıştır (Lo R/S, GPH, Local Whittle)
bist-hurst validate --suite memory --quick

# Resmî BIST100 taraması (Günlük N=250 + Haftalık N=156, kapanmış barlar)
# (çeyrek geçişinde / >=30 günde otomatik günceller; kapatmak için --no-universe-update)
bist-hurst scan --index XU100 --tf D,W
bist-hurst scan --index XU100 --tf D,W --no-universe-update

# THYAO ve ASELS çoklu zaman dilimi profili ve rolling H* geçmişi
bist-hurst ticker THYAO --tf D,W,M --history
bist-hurst ticker ASELS --tf D,W,M --history

# Kendi CSV dosyan üzerinden çevrimdışı Hurst tahmini (isteğe bağlı Lo R/S + GPH + Local Whittle)
bist-hurst estimate --csv veri.csv --column Close --diagnostics

# VİOP sürekli kontrat roll ve spot–vadeli H* ayrışması (çevrimdışı BYOD CSV)
bist-hurst viop roll --contracts thyao_viop.csv --rule days_before_expiry --adjust ratio --out thyao_cont.csv
bist-hurst viop divergence --spot thyao_spot.csv --futures thyao_viop.csv --window 250 --format json

# Yerel Obsidian Desk web dashboard'ını aç (127.0.0.1:8080, sıfır dış ağ isteği)
bist-hurst serve
```

---

## Obsidian Desk (Yerel Web Dashboard)

`bist-hurst serve` komutu yalnızca `127.0.0.1:8080` üzerinde çalışan, **Node/npm build gerektirmeyen**, **dış CDN/font isteği yapmayan**, sıkı CSP politikasına sahip yerel kurumsal arayüzü açar:

- **Sekme 1 (`EQS SCREENER`):** `D` & `W` yan yana `24px` satırlı tablo, `0.50` eksenine göre 72px inline SVG %95 CI bıyıkları, 3'lü tahminci uyum noktaları ve sürüklenebilir **Split Inspector** (**uPlot** rolling `H*(t) ± 1.96σ0` + Schmitt şeridi + SVG log-log `F(s) vs s`).
- **Sekme 2 (`MAP & VOLCANO`):** Resmî BIST sektör hiyerarşisi treemap'i (`Ana → Alt → Hisse`), kesitsel **Volcano Plot** (`|z|` ⇄ `-log10(p)`) ve tek tıkla **Top-25 CI Forest Plot**.
- **Sekme 3 (`TRANSITIONS`):** Bar-tarihli SQLite Schmitt geçişleri + DQ karantina denetimi.
- **Klavye-öncelikli:** `/` veya `Ctrl+K` komut satırı (`THYAO D`, `ASELS W`, `XBANK`), `↑/↓` canlı inspector, `G` (`GRAB`) JSON/PNG/SVG dışa aktarım, `?` kısayol rehberi.

<p align="center">
  <img src="docs/screenshots/map-volcano.png" alt="Obsidian Desk — BIST Sektör Treemap ve Kesitsel Volcano Plot" width="100%">
</p>

---

## Yol Haritası (Roadmap)

- **v0.1 (yayınlandı):** Resmî **BIST100 spot hisseleri** (`XU100`/`XU050`/`XU030`, çeyreklik/ara dönem otomatik güncelleme ile), `D`/`W`/`M` + deneysel `1H`, saf-NumPy kalibre çekirdek, CLI ve Obsidian Desk yerel arayüz.
- **v0.2 (mevcut):** **VİOP tek hisse vadeli kontratları** (`bist_hurst_regime.viop` — BYOD CSV yükleyici, geriye düzeltmeli sürekli kontrat roll motoru, vade/roll-sıçraması DQ kapısı, eşli dairesel blok bootstrap spot–vadeli $\Delta \hat{H}^*$ ayrışması) ve **kısa/uzun bellek ayrımı** (**Lo modified R/S**, **GPH** ve **Local Whittle** tahminleyicileri + Monte Carlo doğrulama tabloları).
- **Sonrası:** Lisanslı `DataProvider` eklentileri, point-in-time tarihsel `XU100` backtest'i ve piyasa geneli Hurst breadth endeksi.

## Katkıda Bulunanlar

- [@nesthelightbringer](https://github.com/nesthelightbringer) *(proje sahibi)*
- [@adecust](https://github.com/adecust)

Geliştirme kurulumu ve çevrimdışı kalite kapıları için bkz. [CONTRIBUTING.md](CONTRIBUTING.md).

---

Lisans: [MIT](LICENSE).
