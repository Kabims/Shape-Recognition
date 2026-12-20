
LABELS = ["piring", "mangkok", "gelas", "sendok", "kardus"]
UNKNOWN = "tidak_dikenali"

# Ambang awal (hasil kalibrasi 3 foto per kelas, tuning bersama evaluate.py)
SENDOK_ASPECT_MIN = 2.1      # kalibrasi sendok: 2.13 - 5.09
SENDOK_SOLIDITY_MAX = 0.75   # kalibrasi sendok: 0.58 - 0.69


def classify(f: dict) -> str:
    """Mengembalikan salah satu isi LABELS atau 'tidak_dikenali'."""
    if f["aspect_ratio"] >= SENDOK_ASPECT_MIN and f["solidity"] <= SENDOK_SOLIDITY_MAX:
        return "sendok"
    # TODO: piring, mangkok, gelas, kardus - tunggu tabel kalibrasi yang memisahkan
    return UNKNOWN
