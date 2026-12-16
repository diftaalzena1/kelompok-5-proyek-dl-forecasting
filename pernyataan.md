# Pernyataan Kontribusi dan Pemakaian AI

Proyek akhir (EAS) Deep Learning, Kelas C, Track E (Deret Waktu). Prakiraan Beban Listrik 24 Jam ke Depan pada Data PJM East.

| Anggota | NPM |
|---|---|
| Difta Alzena Sakhi | 23083010061 |
| Azizah Zalfa Assyadida | 23083010064 |

Penilaian per orang diambil dari tanya jawab dan pernyataan ini. Isi dokumen ini menggambarkan pekerjaan yang dikerjakan dan dipahami masing-masing anggota.

## 1. Pembagian kontribusi

Kontribusi dibagi seimbang: Difta berfokus pada data dan model, Azizah berfokus pada laporan dan dokumen pendukung. Setiap pekerjaan memiliki satu penanggung jawab utama dan satu pemeriksa, sehingga kedua anggota memahami seluruh alur.

| Pekerjaan | Difta Alzena Sakhi | Azizah Zalfa Assyadida |
|---|---|---|
| Pemilihan topik, dataset, dan track | **Utama:** mengusulkan topik prakiraan beban, memilih dataset PJME, dan menetapkan Track E | Pemeriksa: mencocokkan pilihan dengan aturan dan rubrik EAS |
| Perancangan protokol | **Utama:** split berbasis waktu, `StandardScaler` hanya dari Train, audit kebocoran, kunci Test | **Utama:** rolling-origin tiga lipatan dan bootstrap blok 7 hari berpasangan, termasuk cara membaca CI selisih terhadap DLinear |
| Kode `src/data.py`, `src/models.py` | **Utama:** pembersihan data, windowing, Seasonal Naive, DLinear, 1D-CNN, GRU | Pemeriksa: menelusuri alur data dan arsitektur model |
| Kode `src/train.py`, `src/evaluate.py`, `src/run_all.py` | **Utama:** `train.py` (pelatihan, checkpoint, log, hash bobot) dan `run_all.py` | **Utama:** `evaluate.py` (MAE, RMSE, bootstrap blok, kunci Test) |
| Menjalankan eksperimen di Colab dan mengunduh hasil | **Utama:** menjalankan pipeline di Colab dan mengunduh `runs/` serta bobot | Pemeriksa: memeriksa `runs/log.csv` dan hash bobot di `weights.txt` |
| Analisis hasil dan figur | **Utama:** analisis model (galat per jam, jenis hari, bobot DLinear) dan `src/viz.py` | **Utama:** memverifikasi angka pada tabel dan figur terhadap `runs/*.csv` |
| Penulisan laporan | Pemeriksa: bagian Data, Metodologi, dan Hasil | **Utama:** seluruh naskah laporan IEEE, pemeriksaan angka dan daftar pustaka |
| Proposal, README, model card | **Utama:** `model_card.md` | **Utama:** `proposal` dan `README.md` |
| Presentasi | Menyajikan bagian data, protokol, dan model | Menyajikan bagian hasil, keterbatasan, dan kesimpulan |

Perkiraan porsi kontribusi: Difta 50%, Azizah 50%.

## 2. Pemakaian AI

**Alat:** asisten AI Claude (Anthropic), dipakai lewat antarmuka percakapan (claude.ai). Versi model mengikuti yang tersedia di claude.ai pada saat pengerjaan (Desember 2026).

**Hal yang dibantu AI:**

- Merancang pipeline dan menulis draf kode (`src/`, `main_colab.ipynb`).
- Menyusun draf laporan dan dokumen pendukung (README, model card, proposal, presentasi).
- Seluruh angka pada laporan berasal dari berkas keluaran pipeline yang kami jalankan (`runs/*.csv`, `runs/log.csv`), bukan dari AI.

**Hal yang dikerjakan penulis sendiri:** menetapkan topik dan data, menjalankan pipeline di Colab, memeriksa keluaran terhadap `runs/*.csv` dan `runs/log.csv`, memutuskan klaim apa yang boleh ditulis (termasuk tidak mengklaim CNN lebih baik daripada GRU), memverifikasi referensi, dan menyiapkan presentasi.

**Pemeriksaan keluaran AI:** seluruh kode dijalankan dan seluruh angka diverifikasi terhadap `runs/*.csv` dan `runs/log.csv`; klaim di laporan dibatasi pada data, periode, dan protokol yang diuji.

## 3. Kemampuan menjelaskan kode

Kami masing-masing dapat menjelaskan kode, protokol evaluasi, dan hasil proyek ini tanpa bantuan AI saat tanya jawab, termasuk penempatan window pada split, asal `StandardScaler`, kunci Test, cara kerja DLinear dan 1D-CNN, rolling-origin dan bootstrap blok, serta keterbatasan yang dinyatakan di laporan.

## 4. Pernyataan

Kami menyatakan bahwa:

- (a) kode di repositori ditulis ulang dan tidak menyalin notebook Kaggle atau sumber lain tanpa atribusi;
- (b) data yang dipakai adalah data publik agregat tanpa data pribadi;
- (c) angka pada laporan berasal dari hasil run yang tercatat di `runs/log.csv` (42 entri, semuanya berstatus sukses);
- (d) Test set dibuka satu kali sebagaimana tercatat di `runs/TEST_LOCK.json` (`n_dibuka` = 1);
- (e) kami bertanggung jawab atas seluruh isi laporan dan repositori, termasuk bagian yang dibantu AI.

Desember 2026

| Difta Alzena Sakhi | Azizah Zalfa Assyadida |
|---|---|
| 23083010061 | 23083010064 |
