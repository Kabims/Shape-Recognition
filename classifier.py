LABELS = ["piring", "mangkok", "gelas", "sendok", "kardus"]
UNKNOWN = "tidak_dikenali"

# --- Penyaring noise / latar ---------------------------------------------
AR_MIN = 0.005          # area_ratio minimum; di bawahnya = serpihan noise
HUE_MIN = 65            # benda asli hue 80-110; kayu/pintu/bayangan < 60

# --- Sendok: panjang, ramping, tidak cembung -------------------------------
# Kalibrasi: aspect 2.13-5.09 | solidity 0.58-0.69 | eccentricity 0.90-0.99
SENDOK_ASPECT_MIN = 2.1
SENDOK_SOLIDITY_MAX = 0.75
SENDOK_ECCENTRICITY_MIN = 0.85

# --- Objek bulat cembung: piring/mangkok/gelas ------------------------------
# Foto uji objek bulat utuh: solidity 0.97-1.00, circularity > 0.55
BULAT_SOLIDITY_MIN = 0.93
BULAT_ASPECT_MAX = 2.2
BULAT_CIRC_MIN = 0.65
# Piring paling pucat. hsv_s piring 28-68 | mangkok/gelas 93-161
PIRING_SATURASI_MAX = 90
# Mangkok vs gelas: ukuran relatif terhadap piring dalam foto yang sama
# (mangkok/piring ~0.42-0.55, gelas/piring ~0.13-0.26 pada foto A-E)
MANGKOK_REL_MIN = 0.25
# Cadangan jika tidak ada piring sebagai acuan (foto tunggal): gelas lebih tinggi
GELAS_ASPECT_MIN = 1.18

# --- Kardus: besar, bentuk tidak bulat, tidak ramping -------------------------
# Foto uji kardus: area_ratio 0.28-0.78 | circularity 0.24-0.65 | aspect 1.1-1.8
KARDUS_AREA_MIN = 0.20
KARDUS_CIRC_MAX = 0.65
KARDUS_ASPECT_MAX = 2.1


def _kenali(f: dict) -> str:
    """Label per objek; 'bulat' = piring/mangkok/gelas yang menunggu konteks."""
    hue, sat, _ = f["color_hsv_mean"]
    if f["area_ratio"] < AR_MIN or hue < HUE_MIN:
        return UNKNOWN
    if (f["aspect_ratio"] >= SENDOK_ASPECT_MIN
            and f["solidity"] <= SENDOK_SOLIDITY_MAX
            and f["eccentricity"] >= SENDOK_ECCENTRICITY_MIN):
        return "sendok"
    if (f["solidity"] >= BULAT_SOLIDITY_MIN
            and f["aspect_ratio"] <= BULAT_ASPECT_MAX
            and f["circularity"] > BULAT_CIRC_MIN):
        return "piring" if sat <= PIRING_SATURASI_MAX else "bulat"
    if (f["area_ratio"] >= KARDUS_AREA_MIN
            and f["circularity"] <= KARDUS_CIRC_MAX
            and f["aspect_ratio"] < KARDUS_ASPECT_MAX):
        return "kardus"
    return UNKNOWN


def classify_all(feats: list) -> list:
    """Label untuk semua objek dalam SATU foto (memakai konteks ukuran relatif)."""
    raw = [_kenali(f) for f in feats]
    piring_ar = [f["area_ratio"] for f, r in zip(feats, raw) if r == "piring"]
    acuan = max(piring_ar) if piring_ar else None
    hasil = []
    for f, r in zip(feats, raw):
        if r == "bulat":
            if acuan:
                r = "mangkok" if f["area_ratio"] / acuan >= MANGKOK_REL_MIN else "gelas"
            else:
                r = "gelas" if f["aspect_ratio"] >= GELAS_ASPECT_MIN else "mangkok"
        hasil.append(r)
    return hasil


def classify(f: dict) -> str:
    """Klasifikasi satu objek tanpa konteks (untuk kompatibilitas/uji cepat)."""
    return classify_all([f])[0]