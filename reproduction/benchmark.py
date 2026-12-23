"""Measure fused forward-pass latency, excluding host transfers and preprocessing."""
import argparse
import time
import torch
from ultralytics import RTDETR
from ultralytics.utils.torch_utils import select_device


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights', required=True)
    p.add_argument('--device', default='0')
    p.add_argument('--warmup', type=int, default=200)
    p.add_argument('--iterations', type=int, default=1000)
    p.add_argument('--imgsz', type=int, default=640)
    a = p.parse_args()
    if a.warmup < 0 or a.iterations < 1:
        p.error('Expected nonnegative warmup and positive iterations')
    device = select_device(a.device)
    model = RTDETR(a.weights).model.to(device).float().eval()
    x = torch.rand(1, 3, a.imgsz, a.imgsz, device=device)
    ref = model(x)[0]
    model.fuse(verbose=False).eval()
    pred = model(x)[0]
    if not torch.isfinite(pred).all():
        raise RuntimeError('Non-finite fused output')
    print('Encoder:', type(model.model[10]).__name__, 'deployed parameters:',
          sum(p.numel() for p in model.parameters()))
    print('Max absolute change by query index (query order can change):',
          (pred-ref).abs().max().item())
    for _ in range(a.warmup):
        model(x)
    sync = torch.cuda.synchronize if device.type == 'cuda' else lambda: None
    elapsed = 0.
    for _ in range(a.iterations):
        sync()
        start = time.perf_counter()
        model(x)
        sync()
        elapsed += time.perf_counter() - start
    print(vars(a), device, 'FP32 batch=1')
    print(f'{elapsed*1000/a.iterations:.4f} ms/image, {a.iterations/elapsed:.2f} FPS')


if __name__ == '__main__':
    main()
