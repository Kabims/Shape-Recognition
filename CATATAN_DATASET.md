# Catatan Dataset Tahap 2 (Farhan)

Dataset: 46 foto asli, sudah di-crop manual. 15 kalibrasi (`dataset/calibration/<kelas>/`) dan 31 uji (`dataset/testing/`, 86 objek). Foto belum diambil ulang. Kita coba dulu dengan data ini. Bila hasil buruk, catatan di bawah menjadi bahan **Analisis Kegagalan** di laporan.

## Kondisi foto yang berpotensi menimbulkan kegagalan

| # | Kondisi | Foto | Dampak yang diduga |
| --- | --- | --- | --- |
| 1 | Latar tidak polos: serat kayu, dan di beberapa foto kabel, jendela, tirai, lantai | hampir semua | Segmentasi menangkap latar atau memecah objek. Tekstur kayu mirip warna kardus cokelat |
| 2 | Objek putih/abu terang di meja kayu terang | piring_*, C_*, E_* | Kontras rendah. Piring bisa menyatu dengan sorotan cahaya |
| 3 | Mangkok dan gelas sama-sama biru | mangkok_*, gelas_*, A_*, E_* | Warna tidak membedakan. Hanya ukuran dan bentuk yang tersisa |
| 4 | Sudut pandang miring/samping | sebagian besar objek tunggal | Piring dan mangkok menjadi elips. Circularity dan aspect ratio bergeser |
| 5 | Foto objek tunggal ter-crop ketat, objek menyentuh tepi frame | gelas_1, kardus_*, sendok_*, piring_3 | Penentuan latar dari piksel tepi (auto-invert) bisa salah. Objek terpotong tepi |
| 6 | Kardus kalibrasi (putih, kotak ketel, lantai keramik) berbeda dari kardus uji multi-objek (abu-abu, kotak sepatu, meja kayu) | kardus_* vs A_*, D_* | Aturan hasil kalibrasi tidak berlaku pada kardus uji |
| 7 | Piring kalibrasi polos, piring uji ada yang bermotif daun | piring_* vs C_* | Warna/tekstur beda, fitur warna tidak cocok |
| 8 | Mangkok putih (cekung) muncul di uji, kalibrasi hanya mangkok biru | E_1, E_2, E_3 | Salah kelas, atau terhitung piring |
| 9 | Objek menempel atau berdekatan | gelas-kardus: D_1, D_3 (menempel); A_5, D_4 (dekat). Mangkok-piring: C_2, E_1 (dekat) | Kontur menyatu dan terhitung 1 objek. Tugas menyaratkan objek tidak menempel |
| 10 | Bayangan tajam dan pantulan logam | sendok_*, B_3, B_5, D_*, E_2 | Bayangan terbaca objek. Pantulan menimbulkan lubang palsu pada sendok |
| 11 | Foto buram | piring_2 | Tepi tidak jelas, kontur tidak akurat |
| 12 | Banyak objek sekaligus, area besar kardus | A_*, D_* | `area_ratio` objek kecil (sendok) bisa di bawah filter `min_area` |

## Ketidakpastian ground truth (perlu dikonfirmasi tim)
- E_1, E_2, E_3: objek putih cekung dihitung sebagai **mangkok** (sesuai rencana set E: mangkok ×2, piring ×1). E_2 pernah saya hitung piring ×2 lalu diubah menjadi mangkok ×2 setelah crop. Kalau ternyata piring, `labels.json` harus diubah.
- Kardus abu-abu (kotak sepatu) dihitung kelas `kardus`.

## Rencana bila hasil gagal
1. Catat file yang salah dari `python evaluate.py` beserta nomor kondisi di atas.
2. Laporkan ke Bimantara (segmentasi/morfologi) dan Devo (aturan klasifikasi).
3. Foto ulang hanya bila diputuskan bersama, dengan latar polos (kertas HVS), satu jenis kardus, dan jarak antar-objek jelas.
