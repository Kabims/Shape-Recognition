"""Membuat citra uji (600x600, latar hitam, objek putih) dan dataset/labels.json.
Semua posisi ditulis manual (tanpa random), jadi hasilnya selalu sama.
Jalankan: python make_dataset.py
"""
import json
import os

import cv2
import numpy as np

FOLDER = os.path.dirname(os.path.abspath(__file__))  # folder skrip ini
LABELS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]
UKURAN = 600


# ---------- fungsi bantu: tiap fungsi mengembalikan (label, bentuk) ----------

def titik_poligon(cx, cy, r, n, rot):
    """n titik sama sisi di sekitar pusat (cx, cy), radius r, rotasi rot (derajat)."""
    pts = []
    for k in range(n):
        a = np.radians(rot + k * 360 / n)
        pts.append([cx + r * np.cos(a), cy + r * np.sin(a)])
    return np.array(pts, np.int32)


def lingkaran(cx, cy, r):
    return ("lingkaran", ("circle", cx, cy, r))


def segitiga(cx, cy, r, rot=-90):
    return ("segitiga", titik_poligon(cx, cy, r, 3, rot))


def segilima(cx, cy, r, rot=-90):
    return ("segilima", titik_poligon(cx, cy, r, 5, rot))


def bintang(cx, cy, R, r, rot=-90):
    """Bintang 5 sudut = 10 titik, bergantian radius luar R dan dalam r."""
    luar = titik_poligon(cx, cy, R, 5, rot)
    dalam = titik_poligon(cx, cy, r, 5, rot + 36)
    pts = []
    for k in range(5):
        pts.append(luar[k])
        pts.append(dalam[k])
    return ("bintang", np.array(pts, np.int32))


def kotak(cx, cy, w, h, rot=0):
    """Persegi / persegi panjang berukuran w x h, diputar sebesar rot derajat."""
    a = np.radians(rot)
    pts = []
    for dx, dy in [(-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)]:
        pts.append([cx + dx * np.cos(a) - dy * np.sin(a),
                    cy + dx * np.sin(a) + dy * np.cos(a)])
    return ("kotak", np.array(pts, np.int32))


def poligon(label, titik):
    """Poligon dengan titik sudut yang ditulis langsung."""
    return (label, np.array(titik, np.int32))


# ---------- spesifikasi 7 citra ----------

DATA = {
    # 01: satu objek tiap bentuk
    "test_01.png": [
        lingkaran(120, 150, 60),
        segitiga(300, 150, 70),
        kotak(480, 150, 100, 100),
        bintang(200, 430, 85, 35),
        segilima(400, 430, 75),
    ],
    # 02: banyak segitiga dan kotak, beda ukuran
    "test_02.png": [
        segitiga(100, 100, 50),
        kotak(300, 100, 130, 80),
        segitiga(500, 100, 80),
        kotak(100, 300, 70, 70),
        segitiga(300, 300, 85),
        kotak(500, 300, 100, 140),
        segitiga(100, 500, 70),
        kotak(300, 500, 60, 60),
        segitiga(500, 500, 45),
    ],
    # 03: semua bentuk dengan rotasi bermacam-macam, termasuk kotak miring
    "test_03.png": [
        lingkaran(110, 160, 65),
        segitiga(300, 160, 75, 20),
        kotak(490, 160, 100, 100, 30),
        bintang(110, 440, 85, 35, 15),
        segilima(300, 440, 75, 36),
        kotak(490, 440, 130, 60, 60),
    ],
    # 04: hanya lingkaran, 4 buah, ukuran beda
    "test_04.png": [
        lingkaran(130, 150, 40),
        lingkaran(400, 130, 70),
        lingkaran(160, 420, 90),
        lingkaran(440, 400, 55),
    ],
    # 05: campuran 8 objek
    "test_05.png": [
        lingkaran(100, 100, 50),
        segitiga(300, 100, 60),
        bintang(500, 100, 70, 30),
        kotak(100, 300, 70, 70, 45),
        segilima(500, 300, 60),
        segitiga(100, 500, 55, 90),
        lingkaran(300, 500, 60),
        kotak(500, 500, 110, 60),
    ],
    # 06 (sulit): objek sangat kecil (diameter sekitar 10 piksel) di samping objek normal
    "test_06.png": [
        kotak(150, 150, 100, 100),
        segitiga(400, 150, 70),
        lingkaran(150, 420, 60),
        lingkaran(250, 430, 5),
        segilima(450, 430, 70),
        kotak(550, 300, 10, 10),
    ],
    # 07 (sulit): segitiga sangat tumpul, persegi panjang sangat pipih, segilima
    "test_07.png": [
        poligon("segitiga", [(60, 220), (300, 220), (180, 190)]),
        kotak(430, 100, 240, 24),
        segilima(150, 410, 80, 0),
        kotak(420, 430, 200, 22, 25),
    ],
}


def gambar(objek_list):
    img = np.zeros((UKURAN, UKURAN), np.uint8)
    for label, bentuk in objek_list:
        if isinstance(bentuk, tuple):  # lingkaran
            _, cx, cy, r = bentuk
            cv2.circle(img, (cx, cy), r, 255, -1)
        else:
            cv2.fillPoly(img, [bentuk], 255)
    return img


os.makedirs(os.path.join(FOLDER, "dataset"), exist_ok=True)
labels = {}
for nama, objek_list in DATA.items():
    cv2.imwrite(os.path.join(FOLDER, "dataset", nama), gambar(objek_list))
    # ground truth dari spesifikasi di atas, bukan dari program deteksi
    labels[nama] = {k: 0 for k in LABELS}
    for label, _ in objek_list:
        labels[nama][label] += 1

with open(os.path.join(FOLDER, "dataset", "labels.json"), "w") as f:
    f.write("{\n")
    baris = ['  "%s": %s' % (nama, json.dumps(hitung)) for nama, hitung in labels.items()]
    f.write(",\n".join(baris))
    f.write("\n}\n")
print("Selesai: %d citra dan labels.json ditulis ke dataset/" % len(labels))

# ---------- pemeriksaan: objek tidak boleh menempel ----------
print("\nPemeriksaan connected component:")
for nama, hitung in labels.items():
    img = cv2.imread(os.path.join(FOLDER, "dataset", nama), cv2.IMREAD_GRAYSCALE)
    jumlah, _ = cv2.connectedComponents(img)
    jumlah -= 1  # kurangi latar belakang
    total = sum(hitung.values())
    status = "OK" if jumlah == total else "PERINGATAN: berbeda, ada objek menempel?"
    print("%s: komponen=%d, labels.json=%d  %s" % (nama, jumlah, total, status))
