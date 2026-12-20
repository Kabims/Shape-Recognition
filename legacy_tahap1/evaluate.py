"""Evaluasi program deteksi bentuk terhadap ground truth di dataset/labels.json.
Jalankan: python evaluate.py
"""
import json
import os

try:
    from main import run
except ImportError as e:
    print("Gagal mengimpor run() dari main.py:", e)
    print("Pastikan main.py (milik Devo) ada di folder ini dan punya fungsi run(img_path).")
    raise SystemExit(1)

FOLDER = os.path.dirname(os.path.abspath(__file__))  # folder skrip ini
LABELS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]

with open(os.path.join(FOLDER, "dataset", "labels.json")) as f:
    truth = json.load(f)

jumlah_ok = 0
selisih = []  # (file, label, prediksi, seharusnya)

for nama, benar in truth.items():
    pred = run(os.path.join(FOLDER, "dataset", nama))
    print(nama)
    print("  prediksi    :", pred)
    print("  ground truth:", benar)
    if all(pred.get(k, 0) == benar[k] for k in LABELS):
        jumlah_ok += 1
        print("  OK")
    else:
        print("  SALAH")
        for k in LABELS:
            if pred.get(k, 0) != benar[k]:
                selisih.append((nama, k, pred.get(k, 0), benar[k]))

total = len(truth)
print("\nAkurasi per citra: %d/%d = %.1f%%" % (jumlah_ok, total, 100 * jumlah_ok / total))
print("Daftar selisih:")
if not selisih:
    print("  (tidak ada)")
for nama, k, p, b in selisih:
    print("  %s: %s prediksi=%d, seharusnya=%d" % (nama, k, p, b))
