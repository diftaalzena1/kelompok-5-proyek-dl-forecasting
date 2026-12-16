# Model Card dan Datasheet: Prakiraan Beban Listrik 24 Jam (PJME)

Proyek akhir (EAS) Deep Learning, Kelas C, Track E (Deret Waktu). Penulis: Difta Alzena Sakhi (23083010061) dan Azizah Zalfa Assyadida (23083010064). Dokumen ini merangkum batas dan risiko model. Rincian metode dan hasil ada di `laporan.pdf`. Seluruh run dijalankan pada 15 Desember 2026 (UTC), sesuai `runs/log.csv`.

## 1. Rincian model

| | |
|---|---|
| Tugas | Prakiraan titik beban listrik per jam untuk 24 jam ke depan dari riwayat 168 jam (satu deret, univariat ditambah fitur kalender) |
| Model utama | 1D-CNN dilated: 4 lapisan konvolusi (kernel 5, dilasi 1/2/4/8, 48 kanal, aktivasi GELU), kepala MLP 128 unit (dropout 0,1); keluaran = Seasonal Naive-24 + koreksi jaringan; 63.752 parameter; medan reseptif 61 jam |
| Varian ablasi | `cnn_nocal`: tanpa fitur kalender, 50.504 parameter |
| Pembanding | Seasonal Naive-24, Seasonal Naive-168, DLinear (kernel rata-rata bergerak 25; 8.112 parameter; Zeng dkk., 2023) |
| Kandidat yang tidak terpilih | GRU 1 lapis, 64 unit (37.336 parameter) |
| Kerangka kerja | PyTorch 2.14.1+cu130, GPU Tesla T4 |
| Bobot | `weights/` (22 berkas, SHA-256 di `weights.txt`); model final: `cnn_f2017_s{42,123,2026}.pt` |
| Kode | `src/` (jalankan dengan `python src/run_all.py --data_path data/PJME_hourly.csv`) |

## 2. Penggunaan yang dimaksud

- **Dimaksudkan:** eksperimen akademik untuk membandingkan model deret waktu dengan baseline linear pada data beban per jam, dan sebagai contoh protokol evaluasi bebas kebocoran.
- **Di luar cakupan:** pengambilan keputusan operasional sistem tenaga (penjadwalan pembangkit, cadangan daya, penetapan harga), prakiraan pada wilayah atau periode lain tanpa evaluasi ulang, prakiraan horizon selain 24 jam, dan prakiraan probabilistik atau interval prediksi.

## 3. Data (datasheet)

**Motivasi dan sumber.** Dataset publik *Hourly Energy Consumption* di Kaggle (pengguna `robikscube`), berisi beban per jam (MW) dari data PJM Interconnection. Dipakai `PJME_hourly.csv` (wilayah PJM East) sebagai data utama dan `PJMW_hourly.csv` (PJM West) untuk uji lintas-wilayah. Lisensi dan ketentuan pemakaian data mengikuti halaman dataset di Kaggle dan sumber aslinya; keduanya tidak diverifikasi dalam proyek ini, jadi periksa sebelum memakai data di luar keperluan akademik.

**Komposisi.** Satu deret waktu agregat beban per wilayah (satuan MW), tanpa data pribadi dan tanpa atribut individu.

| | PJME (utama) | PJMW (uji lintas-wilayah) |
|---|---|---|
| Baris mentah | 145.366 | 143.206 |
| Awal data | 1 Jan 2002 01.00 | 1 Apr 2002 01.00 |
| Akhir data | 3 Agu 2018 00.00 | 3 Agu 2018 00.00 |
| Pelanggaran urutan waktu | 6.041 | 5.951 |
| Timestamp ganda | 4 | 4 |
| Jam hilang (diimputasi) | 30 (celah terpanjang 1 jam) | 30 (celah terpanjang 1 jam) |
| Jam bersih | 145.392 | 143.232 |

**Penanganan masalah kualitas.** Baris diurutkan menurut waktu; timestamp ganda (jam ganda saat pergantian waktu musim) dirata-rata; jam hilang diimputasi linear dan dikeluarkan dari perhitungan metrik. Interpretasi zona waktu dan DST mengikuti struktur berkas dan tidak diverifikasi terhadap sumber aslinya.

**Pembagian data.**

| Split | Periode | Jam | Rata-rata (MW) | SD (MW) | Min-Maks (MW) |
|---|---|---|---|---|---|
| Train | 2002-2016 | 131.495 | 32.186 | 6.490 | 14.544-62.009 |
| Val | 2017 | 8.760 | 30.652 | 5.992 | 19.255-55.218 |
| Test | 1 Jan-3 Agu 2018 | 5.137 | 31.782 | 6.280 | 19.937-56.609 |

Distribusi tidak stasioner antar-tahun: rata-rata Test 2,9% lebih tinggi daripada periode yang sama pada 2017 (31.782 MW terhadap 30.877 MW).

**Pra-pemrosesan.** Urutkan, rata-ratakan duplikat, indeks ulang ke frekuensi per jam, imputasi jam hilang, `StandardScaler` yang di-fit hanya pada Train, fitur kalender (sin dan cos jam dalam sehari serta hari dalam minggu).

**Pemeliharaan.** Dataset tidak dipelihara oleh penulis. Repositori ini tidak menyertakan data; unduh ulang dari Kaggle (notebook melakukannya otomatis).

## 4. Pelatihan

AdamW (laju belajar 1e-3, peluruhan bobot 1e-4), kerugian Huber (delta 1), batch 512, maksimum 25 epoch, ReduceLROnPlateau (faktor 0,5; kesabaran 2), penghentian dini 4 epoch pada kerugian Val, pemotongan gradien 1,0, seed 42, 123, 2026. Tidak ada augmentasi dan tidak ada penalaan hyperparameter. Pemilihan epoch dan model utama hanya dari Val (kerugian Val terstandarisasi CNN 0,0724 terhadap GRU 0,0773). Data Test tidak dimuat selama pelatihan dan seleksi, lalu dibuka satu kali pada evaluasi akhir.

Biaya komputasi pada GPU Tesla T4 (dari `runs/log.csv`): DLinear sekitar 8-12 detik per run, CNN sekitar 51-98 detik per run, GRU sekitar 48 detik. Total pelatihan seluruh run sekitar 18,5 menit.

## 5. Metrik dan hasil evaluasi

Metrik: MAE dan RMSE (MW) pada jam target asli, dihitung pada origin harian pukul 00.00 (satu prakiraan per hari); MAPE (%) sebagai pelengkap. Jam hasil imputasi dikeluarkan dari metrik. Selang kepercayaan 95% memakai bootstrap blok bergerak 7 hari (2.000 replikasi, hari yang sama untuk semua model).

Test 1 Jan-3 Agu 2018, rata-rata tiga seed (214 hari prakiraan):

| Model | MAE (MW) [CI 95%] | RMSE (MW) | MAPE (%) |
|---|---|---|---|
| Seasonal Naive-24 | 2.531 [2.240-2.838] | 3.398 | 7,91 |
| Seasonal Naive-168 | 3.623 [2.956-4.286] | 4.949 | 11,11 |
| DLinear | 1.695 [1.499-1.875] | 2.478 | 5,14 |
| **1D-CNN (+kalender)** | **1.452 [1.282-1.603]** | **2.129** | **4,37** |
| 1D-CNN tanpa kalender | 1.488 [1.317-1.645] | 2.153 | 4,49 |

- Selisih MAE 1D-CNN terhadap DLinear: -242 MW (CI 95% -340 sampai -144), atau sekitar 14,3% lebih rendah; selisih RMSE -349 MW (CI 95% -506 sampai -191).
- 1D-CNN tanpa kalender tetap lebih baik daripada DLinear: -204 MW (CI 95% -289 sampai -117). Selisih antara CNN dengan dan tanpa kalender tidak diuji berpasangan.
- Rolling-origin (Val 2015, 2016, 2017): CNN lebih baik daripada DLinear 22,0%, 22,0%, dan 23,0% pada MAE; pada Test keunggulan menyempit menjadi sekitar 14%.
- Uji lintas-wilayah PJMW tanpa pelatihan ulang: MAE CNN 254 MW vs DLinear 285 MW (selisih -32 MW, CI 95% -48 sampai -15); CNN tanpa kalender setara DLinear (+2 MW, CI 95% -18 sampai +22).
- Variasi antar-seed pada Test: MAE CNN 1.431-1.474 MW dan DLinear 1.689-1.699 MW; rentang keduanya tidak tumpang tindih.

## 6. Keterbatasan

- **Cakupan Test:** hanya 214 hari (1 Januari-3 Agustus 2018), tidak mencakup akhir tahun; skor Val dan Test tidak sepadan langsung.
- **Satu dataset, satu operator:** PJMW adalah zona tetangga dari operator yang sama, bukan sumber independen.
- **Tiga seed** hanya memberi gambaran kasar variasi pelatihan; selang bootstrap mencerminkan ketidakpastian sampel hari, bukan seed.
- **Pemilihan model:** CNN dipilih atas GRU dari satu seed di Val; GRU tidak diuji pada Test, jadi tidak ada klaim CNN lebih baik daripada GRU.
- **Konvergensi:** sebagian run final mencapai batas 25 epoch; tidak ada penalaan hyperparameter.
- **Tanpa cuaca dan hari libur:** suhu adalah pendorong utama beban listrik tetapi tidak dipakai.
- **Perbandingan tidak sepadan:** CNN dengan kalender dan DLinear memiliki masukan berbeda; perbandingan yang sepadan adalah CNN tanpa kalender terhadap DLinear.
- **Penyebab keunggulan** CNN dan penyempitannya dari Val ke Test tidak diuji. Analisis galat per jam dilakukan pada Val; interpretasi hanya mencakup bobot DLinear.
- **Prakiraan titik** tanpa interval prediksi atau kalibrasi.

## 7. Risiko dan pertimbangan

- **Kinerja menurun pada kondisi baru:** keunggulan CNN atas DLinear turun dari sekitar 23% (Val 2017) ke sekitar 14% (Test). Model dapat menurun lebih jauh pada tahun, musim, atau wilayah yang berbeda dan pada kondisi ekstrem (gelombang panas atau dingin) yang tidak dievaluasi secara khusus di sini.
- **Jam awal horizon:** pada Val, DLinear lebih akurat daripada CNN pada dua jam pertama horizon (jam 00: 124 MW terhadap 314 MW; jam 01: 258 MW terhadap 316 MW).
- **Pemakaian operasional:** galat rata-rata sekitar 1.450 MW (MAPE 4,37%) terlalu besar untuk keputusan operasional tanpa verifikasi tambahan, dan model tidak menyertakan ukuran ketidakpastian.
- **Privasi:** data berupa beban agregat tanpa data pribadi. Risiko privasi dinilai rendah.
- **Dampak lingkungan:** pelatihan ringan (sekitar 18,5 menit di satu GPU T4 untuk seluruh run).

## 8. Reproduksibilitas

Seed (Python, NumPy, PyTorch; cuDNN deterministik), versi paket (`requirements.txt`), log semua run termasuk yang gagal (`runs/log.csv`, 42 entri berstatus sukses), hash bobot (`weights.txt`), audit kebocoran (`runs/leakage_audit.json` dan `runs/leakage_audit_test.json`, keduanya lulus), dan catatan pembukaan Test (`runs/TEST_LOCK.json`, dibuka satu kali) tersedia di repositori. Seluruh pipeline dapat dijalankan ulang dengan satu perintah.

## 9. Rujukan

- A. Zeng, M. Chen, L. Zhang, dan Q. Xu, "Are transformers effective for time series forecasting?," AAAI 2023 (DLinear).
- robikscube, "Hourly Energy Consumption," dataset Kaggle (data PJM Interconnection LLC): <https://www.kaggle.com/datasets/robikscube/hourly-energy-consumption>.
