"""evaluate.py (Farhan) - evaluasi akurasi terhadap dataset/labels.json.

Jalankan: python evaluate.py
Memanggil main.run(img_path) -> dict hitungan per kelas.
Daftar kelas diambil dari labels.json (urutan sesuai LABELS di classifier.py).
"""
import json
import os
import sys

try:
    from main import run
except ImportError as e:
    print("Gagal mengimpor run() dari main.py:", e)
    print("Pastikan main.py (milik Devo) ada di folder ini dan punya fungsi run(img_path).")
    raise SystemExit(1)

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(FOLDER, "dataset")


def main() -> int:
    with open(os.path.join(DATASET, "labels.json"), encoding="utf-8") as f:
        truth = json.load(f)

    labels = list(next(iter(truth.values()))["counts"].keys())
    tp = {k: 0 for k in labels}   # objek benar terdeteksi (min(pred, benar))
    fp = {k: 0 for k in labels}   # kelebihan deteksi (false positive)
    fn = {k: 0 for k in labels}   # objek terlewat (false negative)
    per_kelas_ok = {k: 0 for k in labels}
    jumlah_ok = 0
    selisih = []                  # (file, kelas, prediksi, seharusnya, kondisi)

    for nama, info in truth.items():
        benar = info["counts"]
        path = os.path.join(DATASET, nama)
        try:
            pred = run(path)
        except Exception as e:  # satu citra gagal tidak menghentikan evaluasi
            print(f"{nama}\n  ERROR: {e}\n")
            pred = {k: 0 for k in labels}
        ok = all(pred.get(k, 0) == benar[k] for k in labels)
        jumlah_ok += ok
        print(f"{nama}  [{'OK' if ok else 'SALAH'}]")
        print("  prediksi    :", {k: pred.get(k, 0) for k in labels})
        print("  ground truth:", benar)
        for k in labels:
            p, b = pred.get(k, 0), benar[k]
            tp[k] += min(p, b)
            fp[k] += max(p - b, 0)
            fn[k] += max(b - p, 0)
            if p == b:
                per_kelas_ok[k] += 1
            else:
                selisih.append((nama, k, p, b, info.get("condition", "")))

    total = len(truth)
    print("\n=== REKAPITULASI ===")
    print("Akurasi per citra (hitungan semua kelas tepat): %d/%d = %.1f%%"
          % (jumlah_ok, total, 100 * jumlah_ok / total))
    print("\nAkurasi hitungan per kelas (citra dengan jumlah kelas tepat):")
    for k in labels:
        print("  %-10s %d/%d = %.1f%%  | TP=%d FP=%d FN=%d"
              % (k, per_kelas_ok[k], total, 100 * per_kelas_ok[k] / total,
                 tp[k], fp[k], fn[k]))
    t_tp, t_fp, t_fn = sum(tp.values()), sum(fp.values()), sum(fn.values())
    prec = t_tp / (t_tp + t_fp) if t_tp + t_fp else 0.0
    rec = t_tp / (t_tp + t_fn) if t_tp + t_fn else 0.0
    print("\nTingkat objek: precision=%.1f%%  recall=%.1f%%" % (100 * prec, 100 * rec))

    print("\nDaftar selisih / kesalahan:")
    if not selisih:
        print("  (tidak ada)")
    for nama, k, p, b, cond in selisih:
        jenis = "false positive" if p > b else "terlewat"
        print("  %s: %s prediksi=%d, seharusnya=%d (%s) | %s" % (nama, k, p, b, jenis, cond))
    return 0


if __name__ == "__main__":
    sys.exit(main())
