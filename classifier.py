"""classifier.py (Devo) - aturan klasifikasi bentuk berbasis fitur geometri."""

LABELS = ["lingkaran", "segitiga", "kotak", "bintang", "segilima"]

# Ambang batas (mudah di-tuning saat checkpoint 2)
STAR_SOLIDITY_MAX = 0.80
STAR_VERTICES_MIN = 8
PENTAGON_SOLIDITY_MIN = 0.90
CIRCLE_VERTICES_MIN = 6
CIRCLE_CIRCULARITY_MIN = 0.82


def classify(f: dict):
    """Mengembalikan salah satu isi LABELS, atau None jika tidak dikenali.

    Aturan diterapkan berurutan (sesuai kontrak tim).
    """
    v = f["vertices"]
    solidity = f["solidity"]
    circ = f["circularity"]

    if solidity < STAR_SOLIDITY_MAX and v >= STAR_VERTICES_MIN:
        return "bintang"
    if v == 3:
        return "segitiga"
    if v == 4:
        return "kotak"
    if v == 5 and solidity >= PENTAGON_SOLIDITY_MIN:
        return "segilima"
    if v >= CIRCLE_VERTICES_MIN and circ >= CIRCLE_CIRCULARITY_MIN:
        return "lingkaran"
    return None  # tidak dikenali -> dilewati oleh main.py
