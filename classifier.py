"""classifier.py - klasifikasi 5 objek dunia nyata berbasis aturan fitur klasik (tanpa ML).

Kelas: piring, tumbler, gelas, sendok (termasuk garpu), kardus.
Rentang fitur diturunkan dari `calibrate.py` (`output/calibration_summary.csv`)
dan karakteristik geometri/warna CIE Lab & HSV tiap objek.
"""

LABELS = ["piring", "tumbler", "gelas", "sendok", "kardus"]
UNKNOWN = "tidak_dikenali"

# --- Penyaring noise / artefak latar -----------------------------------------
AR_MIN = 0.0018          # area_ratio minimum agar sendok/garpu tipis tetap terbaca
VERTICES_MIN = 4         # sudut poligon minimum (menolak segitiga sudut tepi frame)
VAL_MIN_DARK = 25.0      # di bawah ini = ruang/lis dinding gelap (kecuali kardus besar)
HUE_MIN_COOL = 70.0      # piring/tumbler/gelas/sendok berada di rentang hue sejuk
HUE_MIN_BOX = 30.0       # kardus hitam-oranye (terutama tampak samping oranye) memiliki hue rendah

# --- Sendok / garpu: sangat memanjang, ramping, eksentrisitas tinggi ---------
# Kalibrasi: aspect 2.95-5.28 | solidity 0.50-0.59 | eccentricity 0.98-0.99
SENDOK_AR_MAX = 0.28
SENDOK_ASPECT_MIN = 2.8
SENDOK_ASPECT_MAX = 11.5
SENDOK_CIRC_MAX = 0.35
SENDOK_SOLIDITY_MAX = 0.80
SENDOK_ECCENTRICITY_MIN = 0.92
SENDOK_VAL_MIN = 32.0
# Cadangan gagang logam lurus bila pantulan memisahkan kepala/gigi garpu
SENDOK_HANDLE_AR_MAX = 0.025
SENDOK_HANDLE_ASPECT_MIN = 4.8
SENDOK_HANDLE_CIRC_MAX = 0.28
SENDOK_HANDLE_ECC_MIN = 0.97
SENDOK_HANDLE_VAL_MIN = 45.0

# --- Tumbler: silinder memanjang warna ungu muda (Lab +a, -b) ----------------
# Kalibrasi: aspect 1.38-3.11 | circularity 0.26-0.56 | eccentricity 0.91-0.96
# Warna ungu periwinkle unik di kuadran Lab a >= 130 dan b <= 125.5
TUMBLER_AR_MIN = 0.040
TUMBLER_ASPECT_MIN = 1.30
TUMBLER_ASPECT_MAX = 4.0
TUMBLER_CIRC_MIN = 0.24
TUMBLER_CIRC_MAX = 0.75
TUMBLER_SOLIDITY_MIN = 0.65
TUMBLER_ECCENTRICITY_MIN = 0.82
TUMBLER_LAB_A_MIN = 130.0
TUMBLER_LAB_B_MAX = 125.5
TUMBLER_VAL_MIN = 42.0

# --- Objek bulat/silinder kompak: piring & gelas -----------------------------
# Kalibrasi piring: circ 0.72-0.87 | sol 0.996 | S 68-76
# Kalibrasi gelas : circ 0.60-0.83 | sol 0.94-0.99 | S 97-167
BULAT_ASPECT_MAX = 2.2
BULAT_CIRC_MIN = 0.50
BULAT_SOLIDITY_MIN = 0.85
BULAT_ECCENTRICITY_MAX = 0.90  # mencakup piring miring pada kalibrasi (cal_piring_03: 0.884)
BULAT_VAL_MIN = 28.0

SINGLE_OBJ_AR_MIN = 0.35
PIRING_SINGLE_SAT_MAX = 85.0
PIRING_SINGLE_SOL_MIN = 0.99
PIRING_MULTI_AR_MIN = 0.080
PIRING_MULTI_CIRC_MIN = 0.65   # selaras dengan kalibrasi (min 0.718) & toleransi gerigi bayangan
PIRING_MULTI_SOL_MIN = 0.97
PIRING_MULTI_EXTENT_MIN = 0.72 # elips/lingkaran piring memiliki extent mendekati pi/4 (~0.785)
PIRING_MULTI_VAL_MIN = 80.0

GELAS_MULTI_AR_MIN = 0.011
GELAS_MULTI_AR_MAX = 0.075
GELAS_ASPECT_MAX = 1.80

# --- Kardus: besar, berbentuk kotak, tidak bulat & tidak ramping -------------
KARDUS_AR_MIN = 0.075
KARDUS_CIRC_MAX = 0.65
KARDUS_ASPECT_MAX = 4.2
KARDUS_SOLIDITY_MIN = 0.70
KARDUS_EXTENT_MIN = 0.55
KARDUS_LAB_B_MIN = 116.0 # kardus berwarna netral/hangat, bukan biru pekat seperti piring/gelas


def _is_kardus(f: dict, hue: float) -> bool:
    _, _, lab_b = f["color_lab_mean"]
    return (
        f["area_ratio"] >= KARDUS_AR_MIN
        and f["circularity"] <= KARDUS_CIRC_MAX
        and f["aspect_ratio"] <= KARDUS_ASPECT_MAX
        and f["solidity"] >= KARDUS_SOLIDITY_MIN
        and f["extent"] >= KARDUS_EXTENT_MIN
        and hue >= HUE_MIN_BOX
        and lab_b >= KARDUS_LAB_B_MIN
    )


def _kenali(f: dict) -> str:
    """Klasifikasi satu kontur berdasarkan fitur geometri dan warna (HSV & Lab)."""
    ar = f["area_ratio"]
    asp = f["aspect_ratio"]
    circ = f["circularity"]
    sol = f["solidity"]
    ecc = f["eccentricity"]
    vtx = f["vertices"]
    hue, sat, val = f["color_hsv_mean"]
    _, lab_a, lab_b = f["color_lab_mean"]

    # 1. Tolak noise kecil, sudut frame segitiga, pantulan putih murni, dan ruang gelap
    if ar < AR_MIN or vtx < VERTICES_MIN:
        return UNKNOWN
    if ar < 0.02 and sat < 15.0 and val > 200.0:
        return UNKNOWN
    if val < VAL_MIN_DARK and not _is_kardus(f, hue):
        return UNKNOWN

    # 2. Sendok / garpu (bentuk utuh maupun gagang logam ramping)
    if (
        hue >= HUE_MIN_COOL
        and ar <= SENDOK_AR_MAX
        and SENDOK_ASPECT_MIN <= asp <= SENDOK_ASPECT_MAX
        and circ <= SENDOK_CIRC_MAX
        and ecc >= SENDOK_ECCENTRICITY_MIN
        and val >= SENDOK_VAL_MIN
    ):
        is_full_cutlery = sol <= SENDOK_SOLIDITY_MAX
        is_handle = (
            ar <= SENDOK_HANDLE_AR_MAX
            and asp >= SENDOK_HANDLE_ASPECT_MIN
            and circ <= SENDOK_HANDLE_CIRC_MAX
            and ecc >= SENDOK_HANDLE_ECC_MIN
            and val >= SENDOK_HANDLE_VAL_MIN
        )
        if is_full_cutlery or is_handle:
            return "sendok"

    # 3. Tumbler (silinder memanjang berwarna ungu muda pada ruang CIE Lab)
    if (
        ar >= TUMBLER_AR_MIN
        and TUMBLER_ASPECT_MIN <= asp <= TUMBLER_ASPECT_MAX
        and TUMBLER_CIRC_MIN <= circ <= TUMBLER_CIRC_MAX
        and sol >= TUMBLER_SOLIDITY_MIN
        and ecc >= TUMBLER_ECCENTRICITY_MIN
        and lab_a >= TUMBLER_LAB_A_MIN
        and lab_b <= TUMBLER_LAB_B_MAX
        and val >= TUMBLER_VAL_MIN
    ):
        return "tumbler"

    # 4. Objek bulat/silinder kompak: piring & gelas
    is_compact_round = (
        hue >= HUE_MIN_COOL
        and val >= BULAT_VAL_MIN
        and asp <= BULAT_ASPECT_MAX
        and circ >= BULAT_CIRC_MIN
        and ecc <= BULAT_ECCENTRICITY_MAX
        and (sol >= BULAT_SOLIDITY_MIN or (sol >= 0.72 and circ >= 0.60))
    )
    if is_compact_round:
        if ar >= SINGLE_OBJ_AR_MIN and lab_b < KARDUS_LAB_B_MIN:
            if sol >= PIRING_SINGLE_SOL_MIN and sat <= PIRING_SINGLE_SAT_MAX:
                return "piring"
            return "gelas"
        if (
            ar >= PIRING_MULTI_AR_MIN
            and circ >= PIRING_MULTI_CIRC_MIN
            and sol >= PIRING_MULTI_SOL_MIN
            and f["extent"] >= PIRING_MULTI_EXTENT_MIN
            and val >= PIRING_MULTI_VAL_MIN
        ):
            return "piring"
        if GELAS_MULTI_AR_MIN <= ar <= GELAS_MULTI_AR_MAX and asp <= GELAS_ASPECT_MAX:
            return "gelas"

    # 5. Kardus (kotak besar persegi panjang)
    if _is_kardus(f, hue):
        return "kardus"

    return UNKNOWN


def classify_all(feats: list) -> list:
    """Label untuk semua objek dalam satu foto."""
    return [_kenali(f) for f in feats]


def classify(f: dict) -> str:
    """Klasifikasi satu objek tanpa konteks (untuk kompatibilitas/uji cepat)."""
    return classify_all([f])[0]
