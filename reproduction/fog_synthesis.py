"""Generate sea fog using matched Depth Anything V2 metric depth arrays."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

BETA_CHOICES = [0.01, 0.015, 0.02, 0.025, 0.03]


IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp")


def estimate_airlight(img_bgr: np.ndarray, depth_m: np.ndarray,
                      far_percentile: float = 95.0, topk: int = 500) -> np.ndarray:
    """Estimate BGR airlight from bright pixels in the far depth region."""
    H, W = depth_m.shape
    far_thr = np.percentile(depth_m, far_percentile)
    mask_far = depth_m >= far_thr

    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
    candidates = np.where(mask_far.flatten())[0]
    if candidates.size == 0:
        candidates = np.arange(H * W)

    gray_flat = gray.flatten()
    k = min(topk, candidates.size)
    idx = candidates[np.argsort(gray_flat[candidates])[-k:]]
    pixels = img_bgr.reshape(-1, 3)[idx].astype(np.float32) / 255.0
    return pixels.mean(axis=0)


def add_sea_fog(img_bgr: np.ndarray,
                depth_m: np.ndarray,
                beta: float = 0.02,
                airlight_bgr=None,
                ground_fog_strength: float = 0.8,
                ground_gamma: float = 2.0,
                t_blur_ksize: int = 21,
                noise_strength: float = 0.02,
                depth_clip_percentile: float = 99.0):
    """Return the foggy BGR image and the transmission map."""
    H, W = img_bgr.shape[:2]

    if depth_m.shape != (H, W):
        depth_m = cv2.resize(depth_m, (W, H), interpolation=cv2.INTER_LINEAR)

    depth_m = depth_m.astype(np.float32)
    dmax = np.percentile(depth_m, depth_clip_percentile)
    depth_m = np.clip(depth_m, 0.0, dmax)

    if airlight_bgr is None:
        A = estimate_airlight(img_bgr, depth_m)  # 0..1 BGR
    else:
        A = (np.array(airlight_bgr, dtype=np.float32) / 255.0)

    y = np.linspace(0, 1, H, dtype=np.float32)[:, None]
    ground_layer = (y ** ground_gamma)
    beta_map = beta * (1.0 + ground_fog_strength * ground_layer)

    t = np.exp(-beta_map * depth_m)

    if noise_strength > 0:
        noise = cv2.GaussianBlur(np.random.randn(H, W).astype(np.float32), (0, 0), 15)
        noise = noise / (noise.std() + 1e-6)
        t = t * np.clip(1.0 + noise_strength * noise, 0.6, 1.4)

    if t_blur_ksize and t_blur_ksize > 1:
        if t_blur_ksize % 2 == 0:
            t_blur_ksize += 1
        t = cv2.GaussianBlur(t.astype(np.float32), (t_blur_ksize, t_blur_ksize), 0)

    t = np.clip(t, 0.0, 1.0)

    J = img_bgr.astype(np.float32) / 255.0
    I = J * t[..., None] + A[None, None, :] * (1.0 - t[..., None])
    foggy = np.clip(I * 255.0, 0, 255).astype(np.uint8)

    return foggy, t


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for key in ('images', 'depth', 'output'):
        p.add_argument('--' + key, type=Path, required=True)
    p.add_argument('--seed', type=int, default=0)
    p.add_argument('--beta', type=float, choices=BETA_CHOICES)
    a = p.parse_args()
    np.random.seed(a.seed)
    pairs = []
    for image in sorted(a.images.iterdir()):
        if image.suffix.lower() not in IMG_EXTS:
            continue
        candidates = [a.depth / (image.stem + suffix)
                      for suffix in ('_raw_depth_meter.npy', '.npy')]
        depth = next((d for d in candidates if d.is_file()), None)
        if depth is None:
            raise FileNotFoundError(candidates)
        pairs.append((image, depth))
    if not pairs:
        p.error('No matching images')
    a.output.mkdir(parents=True, exist_ok=True)
    if any(a.output.iterdir()):
        p.error('Use an empty image output directory')
    with a.output.with_name(a.output.name + '_beta.csv').open('x', newline='', encoding='utf8') as log:
        writer = csv.writer(log)
        writer.writerow(['image', 'depth', 'beta', 'seed'])
        for image, depth in pairs:
            rgb = cv2.imread(str(image))
            d = np.load(depth, allow_pickle=False)
            if rgb is None or d.ndim != 2 or not np.isfinite(d).all() or d.min() < 0:
                raise ValueError(f'Invalid image or depth for {image}')
            beta = a.beta if a.beta is not None else float(np.random.choice(BETA_CHOICES))
            fog, _ = add_sea_fog(rgb, d, beta)
            if not cv2.imwrite(str(a.output / image.name), fog):
                raise OSError(image.name)
            writer.writerow([image.name, depth.name, beta, a.seed])


if __name__ == '__main__':
    main()
