import csv
import os
import statistics as st

from features import extract_features

FOLDER = os.path.dirname(os.path.abspath(__file__))
CAL_DIR = os.path.join(FOLDER, "dataset", "calibration")
OUT_CSV = os.path.join(FOLDER, "output", "calibration_summary.csv")
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
FEATURES = ["area_ratio", "vertices", "aspect_ratio", "circularity", "solidity",
            "extent", "eccentricity", "holes"]


def _scalar_rows(f):
    row = {k: float(f[k]) for k in FEATURES}
    row["hsv_h"], row["hsv_s"], row["hsv_v"] = (float(v) for v in f["color_hsv_mean"])
    return row


def collect():
    """Kembalikan {kelas: [dict fitur objek terbesar tiap foto]}."""
    data = {}
    for kelas in sorted(os.listdir(CAL_DIR)):
        kdir = os.path.join(CAL_DIR, kelas)
        if not os.path.isdir(kdir):
            continue
        rows = []
        for nama in sorted(os.listdir(kdir)):
            if not nama.lower().endswith(VALID_EXTS):
                continue
            feats = extract_features(os.path.join(kdir, nama))
            if not feats:
                print(f"[peringatan] {kelas}/{nama}: tidak ada objek terdeteksi")
                continue
            # foto kalibrasi berisi satu objek: ambil yang terbesar
            rows.append(_scalar_rows(max(feats, key=lambda f: f["area"])))
            if len(feats) > 1:
                print(f"[info] {kelas}/{nama}: {len(feats)} objek terdeteksi, dipakai yang terbesar")
        data[kelas] = rows
    return data


def main():
    data = collect()
    cols = FEATURES + ["hsv_h", "hsv_s", "hsv_v"]
    os.makedirs(os.path.dirname(OUT_CSV), exist_ok=True)
    with open(OUT_CSV, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["kelas", "fitur", "n", "min", "max", "mean", "std"])
        for kelas, rows in data.items():
            for c in cols:
                vals = [r[c] for r in rows]
                if not vals:
                    continue
                sd = st.pstdev(vals) if len(vals) > 1 else 0.0
                w.writerow([kelas, c, len(vals), round(min(vals), 4), round(max(vals), 4),
                            round(st.mean(vals), 4), round(sd, 4)])
    print("%-9s %-13s %8s %8s %8s" % ("kelas", "fitur", "min", "max", "mean"))
    for kelas, rows in data.items():
        for c in cols:
            vals = [r[c] for r in rows]
            if vals:
                print("%-9s %-13s %8.3f %8.3f %8.3f" % (kelas, c, min(vals), max(vals), st.mean(vals)))
        print()
    print("Disimpan:", OUT_CSV)


if __name__ == "__main__":
    main()
