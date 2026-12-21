# Kerangka Laporan Tahap 2 (maks. 6 halaman) — Real-World Object Detection

Status: kerangka. Isi `[TODO]` dilengkapi setelah kode `.py` disesuaikan ke kelas `tumbler` dan hasil `calibrate.py`, `--save-pipeline`, serta `evaluate.py` final tersedia.

## 1. Profil Domain & Tabel Kalibrasi Fitur

**Domain:** peralatan makan/minum dan kemasan rumah tangga. **Latar:** meja marmer putih (tumbler & set multi-objek baru `A`, `C`, `E`, `F`, `G`), meja kayu terang (set lama `piring`, `gelas`, `sendok`, `B`, `D`), dan lantai keramik (kardus kalibrasi). **Pencahayaan:** lampu ruangan tanpa flash serta beberapa foto flash redup (`A_1`–`A_3`, `C_1`).

| Kelas | Objek | Ciri pembeda utama (dugaan awal, verifikasi dengan `calibrate.py`) | Catatan foto |
| --- | --- | --- | --- |
| `piring` | piring keramik putih (kalibrasi/lama) & piring biru (uji marmer) | Bulat pipih, area sedang-besar, circularity dan solidity tinggi | Varian putih kontras rendah di kayu terang; varian biru kontras baik di meja marmer |
| `tumbler` | tumbler stainless ungu muda (periwinkle) dengan tutup hitam | Silinder memanjang, aspect ratio sedang-tinggi, solidity tinggi, hue biru-ungu | Tampak rebah vs berdiri mengubah aspect ratio; tutup hitam bisa menyatu dengan latar gelap |
| `gelas` | gelas plastik biru (kalibrasi/lama) & gelas abu gelap (uji marmer) | Bulat/silinder lebih kecil dari piring dan lebih pendek dari tumbler | Varian uji di meja marmer berwarna abu gelap sehingga fitur warna berbeda dari kalibrasi |
| `sendok` | sendok logam (kalibrasi/lama) & garpu logam bergagang motif (uji marmer) | Aspect ratio sangat tinggi, solidity rendah, eccentricity tinggi, warna abu logam | Pantulan logam, bayangan tajam; gigi garpu menurunkan solidity |
| `kardus` | kotak kardus putih (kalibrasi), abu-abu (set `D`), & kotak keyboard hitam-oranye (set marmer) | Persegi panjang, area besar, solidity tinggi, vertices 4 s.d. 6 | Varian uji multi-objek memiliki warna gelap dan gambar tercetak di permukaan |

Tabel rentang fitur per kelas: `[TODO: output/calibration_summary.csv dari calibrate.py]`.

## 2. Visualisasi Tahapan Pipeline

Sampel: `[TODO: pilih 1 citra]`. Gambar: Citra Asli → Pra-pemrosesan → Segmentasi → Morfologi → Hasil Deteksi (`--save-pipeline` atau `app.py`).

## 3. Evaluasi & Analisis Kegagalan

- Dataset: **52 foto asli** (**15 kalibrasi**, **37 uji**, total **95 objek**). Set uji terdiri dari **10 foto objek tunggal** (2 per kelas) dan **27 foto multi-objek** (2 sampai 5 objek per foto, set `A`–`G`).
- Hasil `python evaluate.py`: `[TODO akurasi per citra / per kelas / precision-recall]`.
- Analisis kegagalan: `[TODO]`. Rincian kondisi foto ada di `CATATAN_DATASET.md`. Hal yang perlu diperiksa dari foto:
  - perbedaan varian fisik objek antara foto kalibrasi dan foto uji multi-objek di meja marmer (warna piring, gelas, kardus, serta garpu yang dianotasi sebagai `sendok`);
  - tutup hitam tumbler yang kontrasnya berbeda dari badan ungu muda dan berisiko menyatu dengan latar dinding gelap (`A_3`, `C_1`);
  - variasi orientasi tumbler (rebah vs berdiri) serta bayangan panjang tumbler dan gelas yang mendekati objek lain;
  - piring putih terang dan kardus putih terhadap latar terang (kontras rendah), serta gambar tercetak pada kardus keyboard hitam-oranye;
  - pantulan logam dan bayangan tajam pada sendok/garpu;
  - latar tidak polos (serat kayu, urat marmer, ubin keramik, lis dinding, dan sebagian tepi lantai/kaki di sudut frame).
