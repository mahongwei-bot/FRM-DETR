"""Train, validate, predict, or check the portable FRM-DETR detector."""
import argparse
import multiprocessing
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / 'models' / 'FRM-DETR.yaml'


def main():
    parser = argparse.ArgumentParser(description='FRM-DETR: C2f_RMBC + FogMALA + GCConv')
    sub = parser.add_subparsers(dest='command', required=True)
    train = sub.add_parser('train', help='Train on a YOLO-format detection dataset')
    train.add_argument('--data', required=True, help='Dataset YAML')
    train.add_argument('--epochs', type=int, default=100)
    train.add_argument('--seed', type=int, default=0)
    train.add_argument('--batch', type=int, default=8)
    train.add_argument('--workers', type=int, default=4)
    train.add_argument('--weights', help='Optional checkpoint for initializing a new training run')
    val = sub.add_parser('val', help='Evaluate a trained checkpoint')
    val.add_argument('--data', required=True)
    val.add_argument('--weights', required=True)
    val.add_argument('--batch', type=int, default=8)
    val.add_argument('--workers', type=int, default=4)
    val.add_argument('--split', choices=['val', 'test', 'train'], default='val')
    predict = sub.add_parser('predict', help='Detect ships in images or videos')
    predict.add_argument('--weights', required=True)
    predict.add_argument('--source', required=True)
    predict.add_argument('--conf', type=float, default=0.25)
    check = sub.add_parser('check', help='Build the model and check a synthetic forward pass')
    check.add_argument('--weights', help='Optional checkpoint to check instead of the YAML')
    for command, p in sub.choices.items():
        p.add_argument('--device', default=None, help='0 for GPU; cpu for CPU; default auto')
        p.add_argument('--imgsz', type=int, default=640)
        if command != 'check':
            p.add_argument('--project', default=str(ROOT / 'runs'))
            p.add_argument('--name', default=f'FRM-DETR-{command}')
    args = parser.parse_args()
    if args.imgsz < 128 or args.imgsz % 32:
        parser.error('--imgsz must be a multiple of 32 and at least 128')
    for field in ('weights', 'data'):
        value = getattr(args, field, None)
        if value and not Path(value).is_file():
            parser.error(f'{field} file does not exist: {value}')
    os.environ.setdefault('YOLO_CONFIG_DIR', str(ROOT / '.settings'))
    os.environ.setdefault('YOLO_AUTOINSTALL', 'false')
    from ultralytics import RTDETR
    import torch
    if args.command == 'check':
        from ultralytics.nn.tasks import RTDETRDetectionModel
        from ultralytics.utils.torch_utils import select_device
        torch.set_num_threads(min(torch.get_num_threads(), 4))
        device = select_device(args.device or ('0' if torch.cuda.is_available() else 'cpu'))
        model = (RTDETR(str(Path(args.weights).resolve())).model if args.weights else
                 RTDETRDetectionModel(str(MODEL), verbose=False))
        model = model.float().to(device).eval()
        with torch.inference_mode():
            pred = model(torch.zeros(1, 3, args.imgsz, args.imgsz, device=device))[0]
        expected = (1, model.model[-1].num_queries, model.model[-1].nc + 4)
        if tuple(pred.shape) != expected or not torch.isfinite(pred).all():
            raise RuntimeError(f'Invalid model output: shape={tuple(pred.shape)}, expected={expected}')
        label = Path(args.weights).name if args.weights else MODEL.name
        print(f'OK: {label}; encoder={type(model.model[10]).__name__}; '
              f'device={device}; output={list(pred.shape)}; '
              f'parameters={sum(p.numel() for p in model.parameters()):,}')
        return
    common = dict(imgsz=args.imgsz, device=args.device, project=args.project, name=args.name)
    if args.command == 'train':
        model = RTDETR(str(MODEL))
        if args.weights:
            model.load(str(Path(args.weights).resolve()))
        model.train(data=str(Path(args.data).resolve()), epochs=args.epochs, batch=args.batch,
                    workers=args.workers, seed=args.seed, amp=False, cache=False, **common)
    elif args.command == 'val':
        RTDETR(str(Path(args.weights).resolve())).val(
            data=str(Path(args.data).resolve()), batch=args.batch, workers=args.workers,
            split=args.split, **common)
    else:
        for _ in RTDETR(str(Path(args.weights).resolve())).predict(
                source=args.source, conf=args.conf, save=True, stream=True, **common):
            pass


if __name__ == '__main__':
    multiprocessing.freeze_support()
    main()
