import argparse
import os
import sys

import cv2
import numpy as np

from features import extract_features, extract_features_from_mask, get_default_config
from classifier import classify_all, LABELS, UNKNOWN

OUTPUT_DIR = "output"
VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp")
COLORS = {"piring": (255, 160, 0), "tumbler": (220, 110, 255), "gelas": (255, 0, 200),
          "sendok": (0, 220, 0), "kardus": (0, 120, 255)}


def _pisah_jembatan_closing(feats, labels, stages, config=None):
    """Pisahkan kembali kontur `tidak_dikenali` yang terjembatani oleh operasi closing.

    Jika suatu kontur tidak dikenali namun sebelum closing (pasca-opening) terdiri atas
    >=2 komponen terpisah, closing dijalankan ulang per komponen tanpa menjembatani
    komponen lain. Perubahan diterapkan hanya bila menghasilkan minimal satu objek dikenali.
    """
    kandidat = [f for f, lbl in zip(feats, labels) if lbl == UNKNOWN and f["area_ratio"] >= 0.015]
    if not kandidat:
        return None

    cfg = get_default_config()
    if config:
        for k, v in config.items():
            if v is not None:
                cfg[k] = v

    close_k = int(round(cfg.get("close_ksize", 5)))
    close_iter = int(cfg.get("close_iterations", 1))
    if close_k <= 1 or close_iter <= 0:
        return None
    if close_k % 2 == 0:
        close_k += 1

    shape_name = str(cfg.get("morph_shape", "ellipse")).lower()
    morph_shape = cv2.MORPH_RECT if shape_name == "rect" else cv2.MORPH_ELLIPSE
    open_k = int(round(cfg.get("open_ksize", 3)))
    open_iter = int(cfg.get("open_iterations", 1))
    if open_k > 1 and open_k % 2 == 0:
        open_k += 1

    opened = stages["segmented"].copy()
    if open_k > 1 and open_iter > 0:
        k_open = cv2.getStructuringElement(morph_shape, (open_k, open_k))
        opened = cv2.morphologyEx(opened, cv2.MORPH_OPEN, k_open, iterations=open_iter)

    _, op_lbl = cv2.connectedComponents(opened)
    k_close = cv2.getStructuringElement(morph_shape, (close_k, close_k))
    k_gap = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))

    mor = stages["morphology"]
    h, w = mor.shape[:2]
    min_sub_px = max(100, int(0.0015 * h * w))
    updated = mor.copy()
    changed = False

    for f in kandidat:
        x, y, cw, ch = f["bbox"]
        blob_mask = np.zeros((ch, cw), dtype=np.uint8)
        off = np.array([[[x, y]]], dtype=np.int32)
        cv2.drawContours(blob_mask, [f["contour"] - off], -1, 255, cv2.FILLED)
        in_blob = (blob_mask > 0) & (mor[y:y + ch, x:x + cw] > 0)

        sub_ids, sub_cnts = np.unique(op_lbl[y:y + ch, x:x + cw][in_blob], return_counts=True)
        sig_ids = [int(i) for i, c in zip(sub_ids, sub_cnts) if i > 0 and c >= min_sub_px]
        if len(sig_ids) < 2:
            continue

        x0, y0 = max(0, x - close_k), max(0, y - close_k)
        x1, y1 = min(w, x + cw + close_k), min(h, y + ch + close_k)
        roi_op = op_lbl[y0:y1, x0:x1]

        rebuilt = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
        for sid in sig_ids:
            comp = (roi_op == sid).astype(np.uint8) * 255
            closed = cv2.morphologyEx(comp, cv2.MORPH_CLOSE, k_close, iterations=close_iter)
            other = ((roi_op > 0) & (roi_op != sid)).astype(np.uint8) * 255
            closed[cv2.dilate(other, k_gap) > 0] = 0
            rebuilt = np.maximum(rebuilt, closed)

        # Terima pemisahan hanya bila benar-benar mengenali minimal satu objek
        sub_mask = np.zeros((h, w), dtype=np.uint8)
        sub_mask[y0:y1, x0:x1] = rebuilt
        sub_feats = extract_features_from_mask(sub_mask, stages["original"], config=cfg)
        if any(lbl != UNKNOWN for lbl in classify_all(sub_feats)):
            updated[y:y + ch, x:x + cw][in_blob] = 0
            updated[y0:y1, x0:x1] = np.maximum(updated[y0:y1, x0:x1], rebuilt)
            changed = True

    return updated if changed else None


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
    labels = classify_all(feats)
    unmerged_mask = _pisah_jembatan_closing(feats, labels, stages, config=config)
    if unmerged_mask is not None:
        stages["morphology"] = unmerged_mask
        feats = extract_features_from_mask(unmerged_mask, stages["original"], config=config)
        labels = classify_all(feats)
    counts = {label: 0 for label in LABELS}
    objects, unrecognized = [], 0
    for f, label in zip(feats, labels):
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