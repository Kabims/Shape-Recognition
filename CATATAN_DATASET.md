# Catatan Dataset Tahap 2 (Farhan)

Dataset diperbarui dengan mengganti kelas **`mangkok`** menjadi **`tumbler`** (5 kelas: `piring`, `tumbler`, `gelas`, `sendok`, `kardus`).

Total dataset: **52 foto asli** (`dataset/Tahap_2/`), terdiri dari **15 kalibrasi** (`dataset/calibration/<kelas>/`, 3 per kelas) dan **37 uji** (`dataset/testing/test_01.jpg`–`test_37.jpg`, **95 objek**: 10 foto objek tunggal dan 27 foto multi-objek). Foto tunggal `tumbler_1`–`tumbler_5` sudah di-crop rapi dengan margin sedang (menghilangkan latar dinding/sapu berlebih tanpa membuat objek menyentuh tepi frame).

## Komposisi set uji (`dataset/testing/`)

| Rentang | Sumber (`Tahap_2/`) | Jumlah foto | Isi & latar |
| --- | --- | --- | --- |
| `test_01`–`test_10` | `*_4.jpeg`, `*_5.jpeg` | 10 | Objek tunggal (2 per kelas; `tumbler_4`–`5` & `kardus_4`–`5` di meja marmer putih, kelas lain di meja kayu) |
| `test_11`–`test_13` | `A_1`–`A_3` | 3 | 5 kelas campur (`piring`, `tumbler`, `gelas`, `sendok` [garpu], `kardus`), meja marmer putih |
| `test_14`–`test_18` | `B_1`–`B_5` | 5 | `gelas` + 2 `sendok`, meja kayu (set lama dipertahankan) |
| `test_19`–`test_23` | `C_1`–`C_5` | 5 | Kombinasi bertumbler (3–4 objek: `C_1` piring+tumbler+kardus; `C_2`–`C_4` tumbler+gelas+garpu; `C_5` piring+tumbler+gelas+garpu), meja marmer putih |
| `test_24`–`test_27` | `D_1`–`D_4` | 4 | `gelas` + `sendok` + `kardus` abu-abu, meja kayu (set lama dipertahankan) |
| `test_28`–`test_31` | `E_1`–`E_4` | 4 | `piring` + `kardus` (+ garpu pada `E_1`), meja marmer putih |
| `test_32`–`test_34` | `F_1`–`F_3` | 3 | `gelas` + garpu + `kardus`, meja marmer putih |
| `test_35`–`test_37` | `G_1`–`G_3` | 3 | `piring` + `gelas` + garpu, meja marmer putih |

Ringkasan jumlah ground truth objek di set uji (95 objek): `piring` = 14, `tumbler` = 10, `gelas` = 24, `sendok` = 30 (termasuk garpu pada set meja marmer), `kardus` = 17.

## Kondisi foto yang berpotensi menimbulkan kegagalan

| # | Kondisi | Foto | Dampak yang diduga |
| --- | --- | --- | --- |
| 1 | Latar tidak polos: serat kayu, urat marmer abu-abu, lis dinding hitam, lantai keramik, serta sebagian kaki/lantai di tepi frame | hampir semua (`E_2`, `E_4`, `C_5`, `G_2`, `tumbler_2`–`4`) | Segmentasi menangkap latar/urat marmer/kaki atau memecah objek; garis lis dinding di atas tumbler bisa terbaca objek |
| 2 | Variasi fisik objek berbeda antara kalibrasi dan uji multi-objek meja marmer (piring putih vs biru, gelas biru vs abu gelap, sendok vs garpu bergagang motif, kardus keyboard hitam-oranye vs kotak sepatu abu-abu pada set `D`) | kalibrasi vs `A_*`, `C_*`, `D_*`, `E_*`, `F_*`, `G_*` | Fitur warna (HSV) dan tekstur hasil kalibrasi belum tentu cocok dengan varian warna baru; cetak keyboard putih pada kardus hitam berisiko memecah kontur kardus |
| 3 | Tutup tumbler berwarna hitam pekat, sedangkan badan berwarna ungu muda (periwinkle) | `tumbler_*`, `A_*`, `C_*` | Tutup hitam bisa terpisah dari badan ungu saat segmentasi atau menyatu dengan latar dinding gelap (`A_3`, `C_1`) |
| 4 | Orientasi tumbler bervariasi (rebah horizontal/vertikal vs berdiri tampak atas/miring) | `tumbler_1` & `A_1`–`A_2` vs `tumbler_2`–`5`, `A_3`, `C_*` | Aspect ratio, circularity, dan luas proyeksi tumbler berubah signifikan antar-sudut pandang |
| 5 | Bayangan panjang/tegas dari tumbler, gelas, dan kardus | `C_2`–`C_5`, `E_3`, `F_2`–`F_3`, `G_1`–`G_3`, `B_3`–`B_4`, `D_*` | Bayangan panjang tumbler mendekati garpu (`C_3`, `C_4`) atau bayangan gelas jatuh ke piring (`G_2`, `G_3`) sehingga kontur bisa menyatu atau terbaca objek palsu |
| 6 | Garpu logam dianotasi sebagai kelas `sendok` | `A_*`, `C_2`–`C_5`, `E_1`, `F_*`, `G_*` | Celah antar-gigi garpu dan gagang bermotif biru menurunkan solidity dan dapat memecah kontur menjadi fragmen kecil |
| 7 | Foto objek tunggal lama ter-crop ketat / objek dekat tepi frame | `gelas_1`, `sendok_*`, `piring_3`, `E_1`, `F_3` | Penentuan latar dari piksel tepi (auto-invert) bisa salah; objek dekat tepi berisiko terpotong |
| 8 | Objek menempel atau sangat berdekatan | gelas-kardus: `D_1`, `D_3` (menempel), `D_4` (dekat) | Kontur menyatu dan terhitung 1 objek |
| 9 | Pencahayaan redup/flash dan pantulan logam/plastik | `A_1`–`A_3`, `C_1`, `B_2`, `B_5`, `D_1`–`D_3`, `sendok_*` | Kontras latar tepi gelap pada foto flash; pantulan menimbulkan lubang palsu pada sendok/piring |
| 10 | Foto buram | `piring_2` | Tepi tidak jelas, kontur tidak akurat |

## Konvensi ground truth & catatan tindak lanjut

- **Garpu pada set foto meja marmer** (`A`, `C_2`–`C_5`, `E_1`, `F`, `G`) dianotasi sebagai kelas **`sendok`** agar sistem tetap menggunakan 5 kelas (`piring`, `tumbler`, `gelas`, `sendok`, `kardus`).
- Foto `Mixed all\WhatsApp Image 2026-12-21 at 19.21.39.jpeg` hanya memuat 3 objek (`piring`, `tumbler`, `kardus`, tanpa gelas dan garpu), sehingga dimasukkan ke set **`C_1`** (`testing/test_19.jpg`).
- Kardus abu-abu (kotak sepatu, set `D`) dan kardus hitam-oranye (kotak keyboard, set `A`, `C_1`, `E`, `F`) semuanya dihitung kelas **`kardus`**.
- **Penyesuaian kode `.py`:** daftar kelas `mangkok` → `tumbler` sudah diperbarui pada `classifier.py`, `main.py`, `tambah_uji.py`, `app.py`, dan `utils/pipelines.py`; segmentasi diperkuat di `preprocess.py`; aturan klasifikasi diselaraskan dengan hasil kalibrasi pada `classifier.py` (`15/15` foto kalibrasi terdeteksi benar); serta pemisahan jembatan morfologi `closing` untuk kontur `tidak_dikenali` ditambahkan di `main.py` & `features.py`.
- **Hasil evaluasi final (`python evaluate.py`):** akurasi per citra **`31/37 = 83.8%`** (`10/10` objek tunggal, `21/27` multi-objek), tingkat objek **precision `100.0%`** dan **recall `90.5%`** (`TP=86`, `FP=0`, `FN=9`; per kelas: `piring 36/37`, `tumbler 35/37`, `gelas 32/37`, `sendok 37/37`, `kardus 36/37`). Sisa 6 citra gagal (semuanya *false negative*): foto flash berlatar dinding gelap (`test_12`, `test_13`, `test_19`), objek gelas menempel kardus (`test_24`, `test_26`), dan bayangan tegas gelas menyentuh tepi piring (`test_37`).
