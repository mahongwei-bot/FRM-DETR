"""Full-frame Grad-CAM++ for a single FRM-DETR image."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import torch
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import select_device


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--image', required=True)
    p.add_argument('--output', default='cam.png')
    p.add_argument('--device', default='0')
    p.add_argument('--layer', type=int, default=20)
    p.add_argument('--imgsz', type=int, default=640)
    p.add_argument('--conf', type=float, default=0.2)
    p.add_argument('--topk', type=int, default=300)
    a = p.parse_args()
    out = Path(a.output)
    if out.suffix.lower() != '.png' or out.exists() or out.with_suffix('.json').exists():
        p.error('Choose a new .png output name')
    if not 0 <= a.conf <= 1 or a.topk < 1:
        p.error('Expected confidence in [0,1] and positive topk')
    image = cv2.imread(a.image)
    if image is None:
        raise ValueError(a.image)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    h, w = rgb.shape[:2]
    device = select_device(a.device)
    model = RTDETR(a.weights).model.float().to(device).eval()
    model.requires_grad_(True)
    x = cv2.resize(rgb, (a.imgsz, a.imgsz), interpolation=cv2.INTER_LINEAR)
    x = torch.from_numpy(x).permute(2, 0, 1).unsqueeze(0).to(device).float() / 255
    features = []
    handle = model.model[a.layer].register_forward_hook(lambda m, i, y: features.append(y))
    try:
        pred = model(x)[0][0]
    finally:
        handle.remove()
    scores, classes = pred[:, 4:].max(1)
    ids = scores.argsort(descending=True)
    ids = ids[scores[ids] >= a.conf][:a.topk]
    if not len(ids):
        raise RuntimeError('No detections above threshold. Check the checkpoint and --conf.')
    act = features[0]
    grad, = torch.autograd.grad(scores[ids].sum(), act)
    # Grad-CAM++ gradient-power approximation, spatial channel weighting.
    act = act.detach()
    g2 = grad.square()
    alpha = g2 / (2*g2 + act.sum((2, 3), keepdim=True)*g2*grad + 1e-6)
    weights = (alpha * grad.relu()).sum((2, 3), keepdim=True)
    cam = (weights * act).sum(1)[0].relu()
    if not torch.isfinite(cam).all() or cam.max() == cam.min():
        raise RuntimeError('Invalid or constant CAM. Check the target layer and detections.')
    cam = ((cam - cam.min()) / (cam.max() - cam.min())).cpu().numpy()
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.imshow(rgb)
    heat = ax.imshow(cv2.resize(cam, (w, h)), cmap='jet', alpha=0.45, vmin=0, vmax=1)
    fig.colorbar(heat, ax=ax, label='Normalized Grad-CAM++ response')
    boxes = []
    for i in ids.tolist():
        cx, cy, bw, bh = pred[i, :4].detach().tolist()
        left, top = (cx-bw/2)*w, (cy-bh/2)*h
        label, score = int(classes[i]), scores[i].item()
        boxes.append(dict(query=i, class_id=label, score=score, xywh_normalized=[cx, cy, bw, bh]))
        ax.add_patch(Rectangle((left, top), bw*w, bh*h, edgecolor='lime', fill=False))
        ax.text(left, max(0, top), f'{label} {score:.2f}', color='white', backgroundcolor='black',
                va='top', clip_on=True)
    ax.set(xlim=(0, w), ylim=(h, 0))
    ax.axis('off')
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180, bbox_inches='tight')
    plt.close(fig)
    info = dict(settings=vars(a), weights_sha256=digest(a.weights), image_sha256=digest(a.image),
                torch_version=torch.__version__, detections=boxes)
    out.with_suffix('.json').write_text(json.dumps(info, indent=2), encoding='utf8')


if __name__ == '__main__':
    main()
