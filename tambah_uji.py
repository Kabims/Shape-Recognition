"""tambah_uji.py (Farhan) - menambah foto uji baru ke dataset/testing dan labels.json.

Contoh:
  python tambah_uji.py "D:/foto/IMG_001.jpg" piring=2 gelas=1 sendok=1 -c "multi-objek, terang, rotasi acak"
Kelas yang tidak disebut dianggap 0.
"""
import argparse
import json
import os
import shutil
import sys

FOLDER = os.path.dirname(os.path.abspath(__file__))
DATASET = os.path.join(FOLDER, "dataset")
LABELS_PATH = os.path.join(DATASET, "labels.json")
KELAS = ["piring", "tumbler", "gelas", "sendok", "kardus"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("foto")
    ap.add_argument("jumlah", nargs="+", help="kelas=jumlah, mis. piring=2")
    ap.add_argument("-c", "--condition", default="")
    a = ap.parse_args()

    counts = {k: 0 for k in KELAS}
    for item in a.jumlah:
        k, _, v = item.partition("=")
        if k not in counts or not v.isdigit():
            print(f"Argumen tidak valid: {item} (kelas: {', '.join(KELAS)})")
            return 1
        counts[k] = int(v)
    if not os.path.isfile(a.foto):
        print("Foto tidak ditemukan:", a.foto)
        return 1

    with open(LABELS_PATH, encoding="utf-8") as f:
        labels = json.load(f)
    ext = os.path.splitext(a.foto)[1].lower().replace(".jpeg", ".jpg")
    if ext not in (".jpg", ".png"):
        print("Ekstensi harus .jpg/.jpeg/.png")
        return 1
    n = len(labels) + 1
    while f"testing/test_{n:02d}{ext}" in labels:
        n += 1
    rel = f"testing/test_{n:02d}{ext}"
    shutil.copy(a.foto, os.path.join(DATASET, rel))
    labels[rel] = {"counts": counts, "condition": a.condition}
    with open(LABELS_PATH, "w", encoding="utf-8") as f:
        json.dump(labels, f, indent=2, ensure_ascii=False)
    print(f"Ditambahkan: {rel} -> {counts}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
