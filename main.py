import argparse
import os
import sys

import cv2
import numpy as np

from features import extract_features
from classifier import classify_all, LABELS, UNKNOWN

OUTPUT_DIR = "output"
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
COLORS = {"piring": (255, 160, 0), "tumbler": (220, 110, 255), "gelas": (255, 0, 200),
          "sendok": (0, 220, 0), "kardus": (0, 120, 255)}


def _draw_overlay(orig_bgr, objects):
    vis = orig_bgr.copy()
    if vis.ndim == 2:
        vis = cv2.cvtColor(vis, cv2.COLOR_GRAY2BGR)
    for i, obj in enumerate(objects, start=1):
        label = obj["label"]
        color = COLORS.get(label, (0, 0, 255))
        x, y, w, h = obj["bbox"]
        cv2.drawContours(vis, [obj["contour"]], -1, color, 2)
        cv2.rectangle(vis, (x, y), (x + w, y + h), color, 1)
        tag = f"#{i} {label}"
        ty = max(y - 8, 20)
        cv2.putText(vis, tag, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(vis, tag, (x, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)
    return vis


def analyze(img_source, config=None) -> dict:
    """Pipeline lengkap. Kontrak dengan app.py (Bimantara):
    counts, objects (fitur + 'label'), unrecognized, overlay, stages, summary_text.
    img_source: path atau array BGR/grayscale.
    """
    feats, stages = extract_features(img_source, return_stages=True, config=config)
    counts = {label: 0 for label in LABELS}
    objects, unrecognized = [], 0
    for f, label in zip(feats, classify_all(feats)):
        obj = dict(f)
        obj["label"] = label
        objects.append(obj)
        if obj["label"] in counts:
            counts[obj["label"]] += 1
        else:
            unrecognized += 1
    overlay = _draw_overlay(stages["original"], objects)
    body = "; ".join(f"{k}={counts[k]}" for k in LABELS)
    return {"counts": counts, "objects": objects, "unrecognized": unrecognized,
            "overlay": overlay, "stages": stages,
            "summary_text": f"Hasil Deteksi Objek: {body}"}


def run(img_path: str) -> dict:
    """Hitungan per kelas, untuk evaluate.py (Farhan)."""
    return analyze(img_path)["counts"]


def _save_pipeline(result, out_path):
    order = [("original", result["stages"]["original"]),
             ("preprocessed", result["stages"]["preprocessed"]),
             ("segmented", result["stages"]["segmented"]),
             ("morphology", result["stages"]["morphology"]),
             ("hasil", result["overlay"])]
    h, w = result["stages"]["original"].shape[:2]
    tw = min(360, w)
    th = max(1, int(round(h * tw / float(w))))
    tiles = []
    for name, im in order:
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
        t = cv2.resize(im, (tw, th), interpolation=cv2.INTER_AREA)
        cv2.rectangle(t, (0, 0), (150, 24), (0, 0, 0), -1)
        cv2.putText(t, name, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        tiles.append(t)
    cv2.imwrite(out_path, np.hstack(tiles))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Deteksi objek dunia nyata (tanpa ML)")
    ap.add_argument("image", help="path citra (.jpg/.jpeg/.png/.bmp)")
    ap.add_argument("--save-pipeline", action="store_true",
                    help="simpan gambar gabungan tahapan ke output/<nama>_pipeline.png")
    args = ap.parse_args(argv)

    if not os.path.isfile(args.image):
        print(f"Citra tidak ditemukan: {args.image}", file=sys.stderr)
        return 1
    if not args.image.lower().endswith(VALID_EXTS):
        print(f"Format tidak didukung. Gunakan: {', '.join(VALID_EXTS)}", file=sys.stderr)
        return 1
    try:
        result = analyze(args.image)
    except (ValueError, OSError) as e:
        print(f"Gagal memproses citra: {e}", file=sys.stderr)
        return 1

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    name = os.path.splitext(os.path.basename(args.image))[0]
    cv2.imwrite(os.path.join(OUTPUT_DIR, f"{name}_hasil.png"), result["overlay"])
    if args.save_pipeline:
        _save_pipeline(result, os.path.join(OUTPUT_DIR, f"{name}_pipeline.png"))
    print(result["summary_text"])
    if result["unrecognized"]:
        print(f"[info] {result['unrecognized']} objek tidak dikenali (tidak dihitung)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())