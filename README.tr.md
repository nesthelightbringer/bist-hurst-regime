# bist-hurst-regime (Türkçe)

> **BIST100** hisseleri için istatistiksel olarak kalibre edilmiş Hurst üssü rejim tespit motoru (DFA-1, Anis–Lloyd R/S, GHE, Wild bootstrap, Benjamini–Hochberg FDR ve durumsuz Schmitt histerezis).

[English README](README.md) · [Metodoloji](docs/methodology.md) · [Sentetik Doğrulama](docs/validation.md)

---

## Neden Bu Kütüphane?

Klasik R/S analizinin kısa pencerelerde ($N=125$) ve sabit `0.40 / 0.60` eşikleriyle uygulanması, saf rastgele yürüyüşte bile sistematik yukarı sapma ($E[\hat{H}_{\text{R/S}}] \approx 0.56\text{–}0.60$), yüksek standart hata ($\sigma_{\hat{H}} \approx 0.08\text{–}0.11$), eşik civarında sahte rejim geçişleri (whipsaw) ve düzeltilmemiş bedelsiz/bölünme kaynaklı bozuk sonuçlar üretir.

`bist-hurst-regime` bu sorunları kökten çözer:

- **Üçlü saf-NumPy tahminleyici** (`scipy` bağımlılığı yok):
  - **Birincil:** İleri + geri segmentasyonlu vektörize **DFA-1** (en güncel barlar asla atılmaz).
  - **İkincil:** Popülasyon standart sapması (`ddof=0`) ve analitik $E[(R/S)_n]$ düzeltmeli **Anis–Lloyd (1976) R/S**.
  - **Teşhis:** Enflasyonist nominal drift'ten arındırılmış profil üzerinde **Genelleştirilmiş Hurst Üssü (GHE, $q=1,2$)**.
- **Sonlu örneklem kalibrasyonu & çoklu test kontrolü:**
  - Ön-hesaplanmış deterministik **Gauss null tablosu** ($\hat{H}^*$, $z$-skoru, %95 güven aralığı).
  - Volatilite kümelenmesini ve kalın kuyruğu koruyan hisse bazlı **Wild (işaret çevirme) bootstrap** testi.
  - Tarama geneli **Benjamini–Hochberg FDR** ($q = 0.10$).
- **Durumsuz Schmitt-tetikleyici histerezis:** Son kapanmış BIST barları (`Europe/Istanbul`) üzerinde deterministik tekrar oynatma; sahte geçiş ve durum dosyası kayması yok.
- **Resmî BIST100 evreni (`XU100`, `XU050`, `XU030`):** Doğrudan Borsa İstanbul resmî endeks bileşen listesinden (`scripts/update_universe.py`), resmî BIST sektör kodları ve >100 gün bayatlık uyarısı ile.
- **BIST Veri Kalitesi (DQ) kapısı & klon koruması:** Kapanmamış barları eler, bayat veriyi ve olası düzeltilmemiş sermaye artırımlarını (Mart 2020 `±%20 → ±%10` marj değişimini dikkate alarak) işaretler; iki farklı hissede özdeş kapanış serisi yakalarsa `DataIntegrityError` fırlatır.

> **Önemli Beklenti Notu:** $N=250$ günlük getiride DFA-1'in null standart hatası $\sigma_0 \approx 0.079$'dur. BIST100 hisselerinin çoğu çoğu zaman `NO_MEMORY` çıkacaktır — **istatistiksel olarak doğru sonuç budur.**

---

## Kurulum & Hızlı Başlangıç

```bash
pip install -e ".[yahoo,cli,web]"

# Resmî XU100 / XU050 / XU030 bütünlüğünü doğrula
bist-hurst universe check

# Sentetik Monte Carlo doğrulama paketini çalıştır
bist-hurst validate --quick

# Resmî BIST100 taraması (Günlük N=250 + Haftalık N=156, kapanmış barlar)
bist-hurst scan --index XU100 --tf D,W

# Tek hisse çoklu zaman dilimi profili ve rolling H* geçmişi
bist-hurst ticker THYAO --tf D,W,M --history

# Kendi CSV dosyan üzerinden çevrimdışı Hurst tahmini
bist-hurst estimate --csv veri.csv --column Close

# Yerel Obsidian Desk web dashboard'ını aç (127.0.0.1:8080, sıfır dış ağ isteği)
bist-hurst serve
```

---

## Yasal Uyarı (SPK)

Bu yazılım yalnızca kantitatif araştırma ve eğitim amaçlıdır. **Sermaye Piyasası Kurulu (SPK) mevzuatı kapsamında yatırım danışmanlığı veya yatırım tavsiyesi niteliği taşımaz.** Yahoo Finance verileri resmî borsa verisi değildir ve bu depoda yeniden dağıtılmamaktadır. Lisans: [MIT](LICENSE).
