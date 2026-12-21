LABELS = ["piring", "mangkok", "gelas", "sendok", "kardus"]
UNKNOWN = "tidak_dikenali"

# --- Sendok: panjang, ramping, tidak cembung -------------------------------
# Kalibrasi sendok : aspect_ratio 2.13-5.09 | solidity 0.58-0.69 | eccentricity 0.90-0.99
# Kelas lain       : aspect_ratio <= 2.13   | solidity >= 0.93 (kecuali kardus)
SENDOK_ASPECT_MIN = 2.1
SENDOK_SOLIDITY_MAX = 0.75
SENDOK_ECCENTRICITY_MIN = 0.85

# --- Objek bulat/cembung: piring, mangkok, gelas ---------------------------
# Kalibrasi piring/mangkok/gelas: solidity 0.93-1.00, aspect_ratio 1.0-2.13
BULAT_SOLIDITY_MIN = 0.93
BULAT_ASPECT_MAX = 2.2

# Piring lebih pucat (saturasi rendah).
# Kalibrasi hsv_s: piring 68-76 | gelas 97-166 | mangkok 113-155
PIRING_SATURASI_MAX = 90

# --- Kardus: kotak, mengisi bounding box-nya hampir penuh -------------------
# Kardus utuh (cal_kardus_03): extent 0.90 | vertices 4 | solidity 0.97 | hsv_s 10
# Objek bulat (piring/mangkok/gelas): extent 0.72-0.79 (lingkaran ideal = pi/4 = 0.785)
KARDUS_EXTENT_MIN = 0.85
KARDUS_VERTICES_MAX = 6
KARDUS_SOLIDITY_MIN = 0.93

# Mangkok lebih terang daripada gelas.
# Kalibrasi hsv_v: mangkok 199-208 | gelas 180-192
MANGKOK_VALUE_MIN = 196


def classify(f: dict) -> str:
    """Mengembalikan salah satu isi LABELS atau 'tidak_dikenali'.

    Aturan diterapkan berurutan; yang paling spesifik lebih dulu.
    """
    aspect = f["aspect_ratio"]
    solidity = f["solidity"]
    eccentricity = f["eccentricity"]
    _, sat, val = f["color_hsv_mean"]

    # 1. Sendok
    if (aspect >= SENDOK_ASPECT_MIN
            and solidity <= SENDOK_SOLIDITY_MAX
            and eccentricity >= SENDOK_ECCENTRICITY_MIN):
        return "sendok"

    # 2. Kardus utuh (kotak): isi bounding box penuh, sudut sedikit
    if (f["extent"] >= KARDUS_EXTENT_MIN
            and f["vertices"] <= KARDUS_VERTICES_MAX
            and solidity >= KARDUS_SOLIDITY_MIN):
        return "kardus"

    # 3. Piring / mangkok / gelas (bentuk bulat cembung, dibedakan lewat warna)
    if solidity >= BULAT_SOLIDITY_MIN and aspect <= BULAT_ASPECT_MAX:
        if sat <= PIRING_SATURASI_MAX:
            return "piring"
        if val >= MANGKOK_VALUE_MIN:
            return "mangkok"
        return "gelas"

    # 4. Tidak cocok aturan mana pun (termasuk kardus yang tersegmentasi pecah)
    return UNKNOWN