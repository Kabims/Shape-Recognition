# Kerangka Laporan Tahap 2 (maks. 6 halaman) — Real-World Object Detection

Status: kerangka. Isi `[TODO]` dilengkapi setelah `calibrate.py`, `--save-pipeline`, dan `evaluate.py` final tersedia.

## 1. Profil Domain & Tabel Kalibrasi Fitur

**Domain:** peralatan makan dan kemasan rumah tangga. **Latar:** meja kayu terang (kardus: lantai keramik). **Pencahayaan:** lampu ruangan, tanpa flash.

| Kelas | Objek | Ciri pembeda utama (dugaan awal, verifikasi dengan calibrate.py) | Catatan foto |
| --- | --- | --- | --- |
| `piring` | piring keramik putih | Bulat pipih, warna putih/abu terang, saturasi rendah | Sulit dibedakan dari latar bila terlalu terang |
| `mangkok` | mangkok plastik biru | Bulat, warna biru (hue HSV), ada bagian dalam dan luar | Tampak miring menghasilkan elips |
| `gelas` | gelas plastik biru | Bulat/silinder, warna biru; mirip mangkok | Pembeda dari mangkok: ukuran, aspect ratio tampak samping |
| `sendok` | sendok logam | Aspect ratio sangat tinggi, solidity rendah, abu logam | Pantulan logam, bayangan tajam |
| `kardus` | kotak kardus putih | Persegi panjang, area besar, solidity tinggi, vertices 4 s.d. 6 | Latar lantai keramik |

Tabel rentang fitur per kelas: `[TODO: output/calibration_summary.csv dari calibrate.py]`.

## 2. Visualisasi Tahapan Pipeline

Sampel: `[TODO: pilih 1 citra]`. Gambar: Citra Asli → Pra-pemrosesan → Segmentasi → Morfologi → Hasil Deteksi (`--save-pipeline` atau `app.py`).

## 3. Evaluasi & Analisis Kegagalan

- Dataset: 46 foto asli (15 kalibrasi, 31 uji). Uji: 10 foto objek tunggal dan 21 foto multi-objek (2 sampai 5 objek per foto).
- Hasil `python evaluate.py`: `[TODO akurasi per citra / per kelas / precision-recall]`.
- Analisis kegagalan: `[TODO]`. Rincian kondisi foto ada di `CATATAN_DATASET.md`. Hal yang perlu diperiksa dari foto:
  - piring putih terang dan kardus putih terhadap latar terang (kontras rendah);
  - kemiripan mangkok dan gelas (warna biru sama);
  - pantulan dan bayangan tajam pada sendok;
  - kardus di lantai keramik dengan pantulan dan garis ubin;
  - sudut pandang miring mengubah bentuk (lingkaran menjadi elips);
  - latar tidak polos (serat kayu, kabel, jendela, tirai).
