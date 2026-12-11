"""main.py (Devo) - CLI, penghitungan, output konsol, dan overlay."""
import os
import sys

import cv2

from features import extract_features
from classifier import classify, LABELS

OUTPUT_DIR = "output"


def _analyze(img_path):
    """Kembalikan list (fitur, label) untuk tiap objek; label None = tidak dikenali."""
    if not os.path.isfile(img_path):
        raise FileNotFoundError(f"Citra tidak ditemukan: {img_path}")
    feats = extract_features(img_path)
    return [(f, classify(f)) for f in feats]


def _save_overlay(img_path, results):
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    vis = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    for f, label in results:
        color = (0, 255, 0) if label else (0, 0, 255)
        cv2.drawContours(vis, [f["contour"]], -1, color, 2)
        x, y, w, h = f["bbox"]
        cv2.putText(vis, label or "?", (x, max(y - 6, 12)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(img_path))[0]
    out_path = os.path.join(OUTPUT_DIR, f"{name}_hasil.png")
    cv2.imwrite(out_path, vis)
    return out_path


def run(img_path: str, save_overlay: bool = False) -> dict:
    """Hitungan per label, mis. {"lingkaran": 1, "segitiga": 3, ...}.

    Dipanggil evaluate.py (Farhan) tanpa menyimpan overlay (default).
    """
    results = _analyze(img_path)
    counts = {label: 0 for label in LABELS}
    for i, (f, label) in enumerate(results, start=1):
        if label is None:
            print(f"[peringatan] objek #{i} tidak dikenali, dilewati "
                  f"(vertices={f['vertices']}, circularity={f['circularity']:.2f}, "
                  f"solidity={f['solidity']:.2f})", file=sys.stderr)
            continue
        counts[label] += 1
    if save_overlay:
        _save_overlay(img_path, results)
    return counts


def format_result(counts: dict) -> str:
    isi = "; ".join(f"{label}={counts[label]}" for label in LABELS)
    return f"Hasil Deteksi Bentuk: {isi}"


def main(argv):
    if len(argv) != 2:
        print("Pemakaian: python main.py <path_citra>", file=sys.stderr)
        return 1
    try:
        counts = run(argv[1], save_overlay=True)
    except FileNotFoundError as e:
        print(e, file=sys.stderr)
        return 1
    print(format_result(counts))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
