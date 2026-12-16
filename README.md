# Prakiraan Beban Listrik 24 Jam ke Depan pada Data PJM East (DLinear vs Jaringan Saraf Ringan)

Proyek akhir (EAS) Deep Learning, Kelas C, Track E (Deret Waktu).

| Anggota | NPM |
|---|---|
| Difta Alzena Sakhi | 23083010061 |
| Azizah Zalfa Assyadida | 23083010064 |

Pertanyaan Track E: apakah model deep learning lebih baik daripada model linear? Proyek ini memprediksi beban listrik PJM East (PJME) per jam untuk 24 jam ke depan dari riwayat 168 jam, dan membandingkan Seasonal Naive, DLinear, dan 1D-CNN (dipilih atas GRU dari data Val) dengan protokol evaluasi bebas kebocoran.

## Cara menjalankan (satu perintah)

Cara termudah adalah Google Colab dengan GPU (*Runtime > Change runtime type > GPU*):

1. Unggah `main_colab.ipynb` ke Colab lalu pilih *Run all*. Sel pertama mengunduh dataset otomatis lewat `kagglehub` (tanpa `kaggle.json`), menulis modul `src/`, lalu menjalankan pipeline.
2. Inti pipeline hanyalah:

```bash
python src/run_all.py --data_path data/PJME_hourly.csv
```

Di mesin lokal, siapkan `data/PJME_hourly.csv` (dan opsional `data/PJMW_hourly.csv`) dari dataset Kaggle, pasang paket di `requirements.txt`, lalu jalankan perintah di atas dari folder akar repositori. Pipeline berjalan di CPU, tetapi jauh lebih lambat.

Data tidak disertakan di repositori. Sumber: <https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption> (berkas `PJME_hourly.csv`; `PJMW_hourly.csv` untuk uji lintas-wilayah).

Pada GPU Tesla T4, seluruh pelatihan memakan sekitar 18,5 menit (jumlah `train_seconds` pada `runs/log.csv`; PyTorch 2.14.1+cu130).

### Opsi tambahan

| Opsi | Fungsi |
|---|---|
| `--smoke` | Uji cepat (epoch dan data dikurangi); keluaran ke `smoke_out/` sehingga Test sungguhan tidak terkunci |
| `--fresh` | Abaikan checkpoint lama dan latih ulang |
| `--no_ablation` | Lewati model utama tanpa fitur kalender |
| `--allow_reopen_test` | Izinkan membuka Test lagi (dicatat di log) |
| `--seeds 42 123 2026` | Seed model final (default sudah seperti ini) |

Jika sesi terputus, jalankan perintah yang sama lagi: checkpoint yang sudah jadi dimuat ulang dan pelatihan dilanjutkan. Checkpoint tidak dipakai bila kode model/pelatihan atau hyperparameter berubah.

Figur untuk laporan dibuat terpisah dari hasil yang tersimpan (tanpa melatih ulang dan tanpa mengevaluasi ulang Test):

```bash
python src/viz.py --data_path data/PJME_hourly.csv           # figures/        (lebar penuh)
python src/viz.py --data_path data/PJME_hourly.csv --kolom   # figures_kolom/  (selebar satu kolom IEEE)
```

## Struktur repositori

```
proyek-dl/
├── README.md              # berkas ini
├── requirements.txt       # versi paket terkunci
├── proposal.pdf           # proposal 2 halaman: masalah, data, track
├── laporan.pdf            # laporan IEEE
├── model_card.md          # model card + datasheet
├── pernyataan.md          # kontribusi anggota dan pemakaian AI
├── main_colab.ipynb       # notebook Colab (menulis src/ dan menjalankan pipeline)
├── weights.txt            # path dan SHA-256 tiap berkas bobot
├── weights/               # bobot model (.pt) dan metadata (.json), total sekitar 3,4 MB
├── runs/
│   ├── log.csv            # semua run, termasuk yang gagal
│   ├── data_report.json, leakage_audit.json, leakage_audit_test.json
│   ├── model_selection.json, rolling_origin.csv
│   ├── test_results.csv, external_results.csv, external_data_report.json
│   └── TEST_LOCK.json     # catatan pembukaan Test set
├── figures/, figures_kolom/
└── src/
    ├── data.py            # pembersihan, split waktu, windowing, audit kebocoran
    ├── models.py          # Seasonal Naive, DLinear, 1D-CNN, GRU
    ├── train.py           # pelatihan, checkpoint, SHA-256 bobot, log
    ├── evaluate.py        # MAE/RMSE, bootstrap blok, kunci Test
    ├── run_all.py         # seluruh pipeline
    └── viz.py             # figur untuk laporan
```

Presentasi (`presentasi_EAS.pptx`) dikumpulkan di luar repositori.

## Protokol anti-kebocoran

- **Split berbasis waktu:** Train 2002-2016, Val 2017, Test 1 Januari sampai 3 Agustus 2018. Window ditempatkan pada split menurut jam target-nya; riwayat masukan 168 jam boleh melintasi batas split karena tersedia saat prakiraan dibuat.
- **Pembersihan:** baris diurutkan menurut waktu; timestamp ganda (jam DST) dirata-rata; 30 jam hilang diimputasi linear dan dikeluarkan dari perhitungan metrik.
- **`StandardScaler` hanya di-fit pada Train** (131.495 jam; pada tiap lipatan rolling-origin, hanya pada data sebelum lipatan itu).
- **Test tidak dimuat selama pengembangan:** audit, pelatihan, seleksi model, dan rolling-origin hanya melihat data sampai akhir 2017, sehingga Test tidak bisa memengaruhi keputusan apa pun. Test tetap dipakai: dibuka satu kali pada evaluasi akhir (setelah semua bobot tersimpan) dan dikunci lewat `runs/TEST_LOCK.json`.
- **Audit otomatis** (`runs/leakage_audit*.json`, keduanya lulus): pemisahan waktu target, asal scaler, imputasi di batas split, dan window target identik antar-split (hash; hasilnya 0).
- **Seleksi hanya dari Val:** penghentian dini, pemilihan epoch, dan pemilihan model utama (CNN atau GRU, 1 seed; kerugian Val terstandarisasi 0,0724 terhadap 0,0773).

## Hasil ringkas (Test 1 Jan-3 Agu 2018, rata-rata 3 seed, CI 95% bootstrap blok 7 hari)

| Model | MAE (MW) [CI 95%] | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| Seasonal Naive-24 | 2.531 [2.240-2.838] | 3.398 | 7,91 |
| Seasonal Naive-168 | 3.623 [2.956-4.286] | 4.949 | 11,11 |
| DLinear | 1.695 [1.499-1.875] | 2.478 | 5,14 |
| 1D-CNN (+kalender) | 1.452 [1.282-1.603] | 2.129 | 4,37 |
| 1D-CNN tanpa kalender | 1.488 [1.317-1.645] | 2.153 | 4,49 |

Selisih MAE 1D-CNN terhadap DLinear: -242 MW (CI 95% -340 sampai -144), sekitar 14,3% lebih rendah. Varian tanpa kalender tetap lebih baik daripada DLinear (-204 MW, CI 95% -289 sampai -117). Keunggulan sekitar 22-23% muncul pada tiga lipatan rolling-origin (Val 2015, 2016, 2017), tetapi menyempit menjadi sekitar 14% pada Test. Pada uji lintas-wilayah PJMW (tanpa pelatihan ulang), CNN dengan kalender lebih baik daripada DLinear (MAE 254 MW terhadap 285 MW), sedangkan CNN tanpa kalender setara DLinear. Rincian lengkap ada di `laporan.pdf` dan `runs/*.csv`.

## Keterbatasan utama

- Test hanya mencakup sebagian tahun 2018 (214 hari) dan tidak memuat akhir tahun.
- Satu dataset dan satu operator; PJMW bukan sumber yang benar-benar independen.
- Tiga seed, tanpa penalaan hyperparameter, dan tanpa data cuaca atau hari libur.
- Pemilihan CNN atas GRU hanya dari satu seed di Val; tidak ada klaim bahwa CNN lebih baik daripada GRU.
- Penyebab keunggulan CNN dan penyempitannya dari Val ke Test tidak diuji.

Daftar lengkap ada di bagian Keterbatasan `laporan.pdf` dan di `model_card.md`.

## Bobot

Bobot ada di `weights/` (22 berkas, hash di `weights.txt`; total sekitar 3,4 MB, sehingga disertakan langsung di repositori dan tidak memerlukan tautan unduhan terpisah). Untuk memastikan berkas tidak berubah:

```bash
sha256sum weights/dlinear_f2017_s42.pt   # bandingkan dengan baris yang sesuai di weights.txt
```

## Pemakaian AI

Asisten AI (Claude, Anthropic) dipakai untuk membantu merancang pipeline, menulis kode, dan menyusun draf laporan serta dokumen pendukung. Kode dijalankan dan hasilnya diperiksa oleh penulis; seluruh angka berasal dari `runs/*.csv` dan `runs/log.csv`. Rincian pemakaian AI dan pembagian kontribusi anggota ada di `pernyataan.md`.

## Rujukan

Zeng dkk., "Are transformers effective for time series forecasting?", AAAI 2023 (DLinear). Kode di repositori ini ditulis ulang dari deskripsi makalah dan tidak menyalin notebook Kaggle apa pun.
