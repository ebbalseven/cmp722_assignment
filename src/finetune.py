"""End-to-end supervised training and fine-tuning of ResNet-18 on STL-10.

Supports all three initializations:
    --init random   : train from scratch
    --init simclr   : fine-tune the SimCLR backbone (--simclr-ckpt ...)
    --init imagenet : fine-tune ImageNet weights

By default, all label fractions train for the same total number of steps as a full-data run
(--epochs). Final metrics are evaluated at the last step without test-set model selection.
"""
from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import (CLASSES, NUM_CLASSES, NpyImageDataset, eval_transform, infinite, labeled_train_set,
                   make_loader, prepare_data, supervised_train_transform)
from .evaluation import classification_metrics
from .models import Classifier, build_backbone
from .utils import (Amp, AverageMeter, Logger, cosine_with_warmup, default_workers, env_info, get_device,
                    save_json, set_lr, set_seed, split_decay_params)

METHOD_NAME = {"random": "scratch", "simclr": "simclr_ft", "imagenet": "imagenet_ft"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", choices=["random", "simclr", "imagenet"], required=True)
    p.add_argument("--simclr-ckpt", default=None)
    p.add_argument("--imagenet-weights-path", default=None)
    p.add_argument("--fraction", type=float, default=1.0, help="fraction of labeled train images used")
    p.add_argument("--seed", type=int, default=0, help="seed for labeled subset and initialization")
    p.add_argument("--epochs", type=int, default=100, help="full-data-equivalent epochs")
    p.add_argument("--no-match-steps", action="store_true", help="use plain epochs over the subset instead")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1, help="backbone learning rate")
    p.add_argument("--head-lr-mult", type=float, default=1.0, help="LR multiplier for the new linear head")
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--warmup-epochs", type=float, default=2)
    p.add_argument("--label-smoothing", type=float, default=0.0)
    p.add_argument("--n-evals", type=int, default=20, help="number of test evaluations logged during training")
    p.add_argument("--img-size", type=int, default=96)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--fake-data", action="store_true")
    p.add_argument("--save-model", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


@torch.no_grad()
def evaluate(model, loader, device, amp):
    model.eval()
    loss_m = AverageMeter()
    preds, labels, feats = [], [], []
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with amp.autocast():
            logits, h = model(x, return_features=True)
        loss_m.update(F.cross_entropy(logits.float(), y).item(), x.size(0))
        preds.append(logits.argmax(1).cpu())
        labels.append(y.cpu())
        feats.append(h.float().cpu())
    model.train()
    preds, labels = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    return loss_m.avg, float((preds == labels).mean()), preds, labels, torch.cat(feats).numpy()


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "metrics.json").exists():
        print(f"[skip] {out} already finished")
        return
    log = Logger(out / "log.txt")
    set_seed(args.seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp = Amp(device, not args.no_amp)
    cache = prepare_data(args.data_root, args.fake_data)

    train_ds = labeled_train_set(cache, args.fraction, args.seed, supervised_train_transform(args.img_size))
    test_ds = NpyImageDataset(cache, "test", transform=eval_transform(args.img_size))
    bs = min(args.batch_size, len(train_ds))
    train_loader = make_loader(train_ds, bs, train=True, workers=args.workers, device=device)
    test_loader = make_loader(test_ds, 256, train=False, workers=args.workers, device=device)

    n_full = len(np.load(Path(cache) / "train_y.npy"))
    full_steps_per_epoch = math.ceil(n_full / args.batch_size)
    steps_per_epoch = full_steps_per_epoch if not args.no_match_steps else len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = min(int(args.warmup_epochs * steps_per_epoch), total_steps // 10)
    eval_every = max(1, total_steps // max(1, args.n_evals))

    backbone = build_backbone(args.init, args.simclr_ckpt, args.imagenet_weights_path)
    model = Classifier(backbone, NUM_CLASSES).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    bb_decay, bb_no_decay = split_decay_params(model.backbone)
    hd_decay, hd_no_decay = split_decay_params(model.fc)
    groups = [
        {"params": bb_decay, "weight_decay": args.weight_decay, "lr_scale": 1.0},
        {"params": bb_no_decay, "weight_decay": 0.0, "lr_scale": 1.0},
        {"params": hd_decay, "weight_decay": args.weight_decay, "lr_scale": args.head_lr_mult},
        {"params": hd_no_decay, "weight_decay": 0.0, "lr_scale": args.head_lr_mult},
    ]
    optimizer = torch.optim.SGD(groups, lr=args.lr, momentum=0.9, nesterov=True)

    config = dict(vars(args), method=METHOD_NAME[args.init], n_train=len(train_ds), total_steps=total_steps,
                  batch_size_eff=bs, env=env_info(device))
    save_json(config, out / "config.json")
    log(f"{config['method']} | fraction {args.fraction} ({len(train_ds)} labeled images) | seed {args.seed} | "
        f"steps {total_steps} | lr {args.lr} (head x{args.head_lr_mult})")

    history = []
    loss_m, acc_m = AverageMeter(), AverageMeter()
    t0 = time.time()
    batches = infinite(train_loader)
    model.train()
    for step in range(total_steps):
        cur_lr = set_lr(optimizer, args.lr, cosine_with_warmup(step, total_steps, warmup_steps))
        x, y = next(batches)
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with amp.autocast():
            logits = model(x)
        loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
        amp.step(loss, optimizer)
        loss_m.update(loss.item(), x.size(0))
        acc_m.update((logits.argmax(1) == y).float().mean().item(), x.size(0))

        if (step + 1) % eval_every == 0 or step + 1 == total_steps:
            test_loss, test_acc, *_ = evaluate(model, test_loader, device, amp)
            rec = {"step": step + 1, "epoch_equiv": (step + 1) / full_steps_per_epoch, "lr": cur_lr,
                   "train_loss": loss_m.avg, "train_acc": acc_m.avg, "test_loss": test_loss, "test_acc": test_acc,
                   "elapsed_s": time.time() - t0}
            history.append(rec)
            save_json(history, out / "history.json")
            log(f"step {step + 1}/{total_steps} train_loss {loss_m.avg:.3f} train_acc {acc_m.avg:.3f} "
                f"test_loss {test_loss:.3f} test_acc {test_acc:.4f}")
            loss_m, acc_m = AverageMeter(), AverageMeter()

    _, _, preds, labels, feats = evaluate(model, test_loader, device, amp)
    metrics = classification_metrics(labels, preds, CLASSES)
    metrics.update(method=config["method"], fraction=args.fraction, seed=args.seed, n_train=len(train_ds),
                   train_time_s=time.time() - t0)
    np.save(out / "features_test.npy", feats.astype(np.float16))
    np.save(out / "labels_test.npy", labels.astype(np.int16))
    np.save(out / "preds_test.npy", preds.astype(np.int16))
    if args.save_model:
        torch.save(model.state_dict(), out / "model.pt")
    save_json(metrics, out / "metrics.json")  # written last to mark completion
    log(f"final test accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
