import math
import sys
import cv2
import numpy as np


def _ensure_dark_background(binary_img: np.ndarray) -> np.ndarray:
    """Memastikan latar belakang hitam (0) dan objek putih (255) dengan memeriksa piksel tepi."""
    border = np.concatenate([
        binary_img[0, :],
        binary_img[-1, :],
        binary_img[:, 0],
        binary_img[:, -1],
    ])
    if np.mean(border) > 127:
        return cv2.bitwise_not(binary_img)
    return binary_img


def extract_features(
    img_path: str,
    thresh_val: int = 127,
    min_area: float = 100.0,
    epsilon_ratio: float = 0.02,
) -> list[dict]:
    """Ekstraksi fitur geometri klasik dari citra biner.

    Mengembalikan list[dict] terurut dari kiri ke kanan (bbox x), dengan key:
    contour, area, perimeter, vertices, aspect_ratio, circularity, solidity, bbox (x, y, w, h).
    """
    gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise FileNotFoundError(f"Citra tidak dapat dibaca atau tidak ditemukan: {img_path}")

    # 1. Binarisasi dan pastikan latar hitam (0), objek putih (255)
    _, binary = cv2.threshold(gray, thresh_val, 255, cv2.THRESH_BINARY)
    binary = _ensure_dark_background(binary)

    # 2. Bersihkan noise kecil menggunakan operasi morfologi opening
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    cleaned = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # 3. Ekstraksi kontur luar saja
    contours, _ = cv2.findContours(cleaned, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    features_list: list[dict] = []

    for cnt in contours:
        area = float(cv2.contourArea(cnt))
        if area < min_area:
            continue

        perimeter = float(cv2.arcLength(cnt, True))
        if perimeter <= 0.0:
            continue

        # 4. Jumlah titik sudut (vertices) via aproximasi poligon
        epsilon = epsilon_ratio * perimeter
        approx = cv2.approxPolyDP(cnt, epsilon, True)
        vertices = int(len(approx))

        # 5. Aspect ratio dari minAreaRect (sisi panjang / sisi pendek, invarian terhadap rotasi)
        _, (w_rect, h_rect), _ = cv2.minAreaRect(cnt)
        short_side = min(w_rect, h_rect)
        long_side = max(w_rect, h_rect)
        aspect_ratio = float(long_side / short_side) if short_side > 0 else 0.0

        # 6. Circularity = 4 * pi * area / perimeter^2
        circularity = float((4.0 * math.pi * area) / (perimeter * perimeter))

        # 7. Solidity = area kontur / area convex hull
        hull = cv2.convexHull(cnt)
        hull_area = float(cv2.contourArea(hull))
        solidity = float(area / hull_area) if hull_area > 0 else 0.0

        # 8. Bounding box untuk overlay & pengurutan
        x, y, w, h = cv2.boundingRect(cnt)

        features_list.append(
            {
                "contour": cnt,
                "area": area,
                "perimeter": perimeter,
                "vertices": vertices,
                "aspect_ratio": aspect_ratio,
                "circularity": circularity,
                "solidity": solidity,
                "bbox": (int(x), int(y), int(w), int(h)),
            }
        )

    # Urutkan objek dari kiri ke kanan (x), lalu atas ke bawah (y) jika sejajar
    features_list.sort(key=lambda item: (item["bbox"][0], item["bbox"][1]))
    return features_list


def _make_dummy_image(save_path: str = "dummy_test.png") -> str:
    """Membuat citra biner dummy 600x600 berisi 5 bentuk dasar untuk uji mandiri."""
    img = np.zeros((600, 600), dtype=np.uint8)

    # 1. Lingkaran (kiri)
    cv2.circle(img, (90, 180), 45, 255, -1)

    # 2. Segitiga
    tri_pts = [
        [int(200 + 55 * math.cos(-math.pi / 2 + i * 2 * math.pi / 3)),
         int(420 + 55 * math.sin(-math.pi / 2 + i * 2 * math.pi / 3))]
        for i in range(3)
    ]
    cv2.fillPoly(img, [np.array(tri_pts, dtype=np.int32)], 255)

    # 3. Kotak
    cv2.rectangle(img, (260, 140), (340, 220), 255, -1)

    # 4. Bintang 5 sudut
    star_pts = []
    for i in range(10):
        angle = -math.pi / 2 + i * (math.pi / 5)
        r = 55 if i % 2 == 0 else 22
        star_pts.append([int(410 + r * math.cos(angle)), int(420 + r * math.sin(angle))])
    cv2.fillPoly(img, [np.array(star_pts, dtype=np.int32)], 255)

    # 5. Segilima (kanan)
    pent_pts = [
        [int(515 + 48 * math.cos(-math.pi / 2 + i * 2 * math.pi / 5)),
         int(180 + 48 * math.sin(-math.pi / 2 + i * 2 * math.pi / 5))]
        for i in range(5)
    ]
    cv2.fillPoly(img, [np.array(pent_pts, dtype=np.int32)], 255)

    cv2.imwrite(save_path, img)
    return save_path


if __name__ == "__main__":
    # Jalankan: python features.py [path_citra_opsional]
    target_path = sys.argv[1] if len(sys.argv) > 1 else _make_dummy_image()
    results = extract_features(target_path)

    print(f"Sumber citra: {target_path} | Total objek terdeteksi: {len(results)}\n")
    header = (
        f"{'No':<4} {'BBox (x,y,w,h)':<20} {'Area':>8} {'Perim':>8} "
        f"{'Vert':>5} {'Aspect':>7} {'Circ':>7} {'Solid':>7}"
    )
    print(header)
    print("-" * len(header))
    for idx, f in enumerate(results, start=1):
        print(
            f"{idx:<4} {str(f['bbox']):<20} {f['area']:>8.1f} {f['perimeter']:>8.1f} "
            f"{f['vertices']:>5d} {f['aspect_ratio']:>7.2f} "
            f"{f['circularity']:>7.3f} {f['solidity']:>7.3f}"
        )