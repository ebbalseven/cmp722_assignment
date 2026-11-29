"""SimCLR pretraining of ResNet-18 on STL-10 (unlabeled + train splits, no labels).

    python -m src.pretrain_simclr --out runs/standard/simclr --epochs 100

Resumes from checkpoint.pt if present. Saves backbone.pt, history.json, and log.txt.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .data import (NUM_CLASSES, NpyImageDataset, TwoViews, eval_transform, make_loader, prepare_data,
                   pretrain_set, simclr_transform)
from .evaluation import knn_accuracy
from .models import SimCLRModel, count_parameters
from .utils import (Amp, AverageMeter, Logger, atomic_torch_save, cosine_with_warmup, default_workers,
                    env_info, get_device, save_json, set_lr, set_seed, split_decay_params)


def nt_xent(z: torch.Tensor, temperature: float):
    """NT-Xent loss for concatenated views z = [z_view1; z_view2] of shape (2N, d).

    Returns (loss, contrastive_accuracy).
    """
    z = F.normalize(z.float(), dim=1)
    n2 = z.size(0)
    n = n2 // 2
    sim = (z @ z.T) / temperature
    self_mask = torch.eye(n2, dtype=torch.bool, device=z.device)
    sim = sim.masked_fill(self_mask, -1e9)
    targets = (torch.arange(n2, device=z.device) + n) % n2
    loss = F.cross_entropy(sim, targets)
    acc = (sim.argmax(dim=1) == targets).float().mean()
    return loss, acc


class LARS(torch.optim.Optimizer):
    """LARS optimizer (You et al., 2017). Parameter groups with lars_exclude=True
    (biases and BatchNorm) use plain SGD with momentum and no trust-ratio scaling.
    """

    def __init__(self, params, lr: float, momentum: float = 0.9, weight_decay: float = 0.0, eta: float = 0.02):
        super().__init__(params, dict(lr=lr, momentum=momentum, weight_decay=weight_decay, eta=eta,
                                      lars_exclude=False))

    @torch.no_grad()
    def step(self, closure=None):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                dp = p.grad
                if not g["lars_exclude"]:
                    if g["weight_decay"] != 0:
                        dp = dp.add(p, alpha=g["weight_decay"])
                    p_norm, d_norm = torch.norm(p), torch.norm(dp)
                    trust = torch.where((p_norm > 0) & (d_norm > 0), g["eta"] * p_norm / d_norm,
                                        torch.ones_like(p_norm))
                    dp = dp.mul(trust)
                state = self.state[p]
                if "mu" not in state:
                    state["mu"] = torch.zeros_like(p)
                mu = state["mu"]
                mu.mul_(g["momentum"]).add_(dp)
                p.add_(mu, alpha=-g["lr"])


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", default="data")
    p.add_argument("--fake-data", action="store_true", help="tiny synthetic data (smoke test only)")
    p.add_argument("--out", default="runs/standard/simclr")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--batch-size", type=int, default=256)
    p.add_argument("--lr", type=float, default=0.4, help="base LR for batch 256 (scaled linearly)")
    p.add_argument("--weight-decay", type=float, default=1e-5)
    p.add_argument("--lars-eta", type=float, default=0.02)
    p.add_argument("--temperature", type=float, default=0.2)
    p.add_argument("--warmup-epochs", type=int, default=10)
    p.add_argument("--proj-hidden", type=int, default=2048)
    p.add_argument("--proj-dim", type=int, default=128)
    p.add_argument("--img-size", type=int, default=96)
    p.add_argument("--max-images", type=int, default=None, help="use a random subset of pretraining images")
    p.add_argument("--knn-every", type=int, default=5, help="kNN monitor frequency in epochs")
    p.add_argument("--knn-k", type=int, default=200)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    if (out / "backbone.pt").exists():
        log(f"SimCLR already finished: {out / 'backbone.pt'}")
        return

    set_seed(args.seed)
    device = get_device(args.device)
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
    amp = Amp(device, not args.no_amp)
    cache = prepare_data(args.data_root, args.fake_data)

    ds = pretrain_set(cache, TwoViews(simclr_transform(args.img_size)), args.max_images)
    loader = make_loader(ds, args.batch_size, train=True, workers=args.workers, device=device, drop_last=True)
    if len(loader) == 0:
        raise ValueError(f"batch size {args.batch_size} larger than the dataset ({len(ds)} images)")
    knn_tr = make_loader(NpyImageDataset(cache, "train", transform=eval_transform(args.img_size)), 512,
                         train=False, workers=args.workers, device=device)
    knn_te = make_loader(NpyImageDataset(cache, "test", transform=eval_transform(args.img_size)), 512,
                         train=False, workers=args.workers, device=device)

    model = SimCLRModel(args.proj_hidden, args.proj_dim).to(device)
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    decay, no_decay = split_decay_params(model)
    base_lr = args.lr * args.batch_size / 256
    optimizer = LARS([{"params": decay, "weight_decay": args.weight_decay},
                      {"params": no_decay, "weight_decay": 0.0, "lars_exclude": True}],
                     lr=base_lr, momentum=0.9, eta=args.lars_eta)

    steps_per_epoch = len(loader)
    total_steps = args.epochs * steps_per_epoch
    warmup_epochs = min(args.warmup_epochs, args.epochs // 5)
    warmup_steps = warmup_epochs * steps_per_epoch

    start_epoch, history = 0, []
    ckpt_path = out / "checkpoint.pt"
    if ckpt_path.exists():
        ckpt = torch.load(ckpt_path, map_location="cpu")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        amp.load_state_dict(ckpt.get("scaler"))
        start_epoch, history = ckpt["epoch"], ckpt["history"]
        log(f"resumed from epoch {start_epoch}")
    else:
        log(f"env: {env_info(device)}")
        log(f"pretraining images: {len(ds)} | steps/epoch: {steps_per_epoch} | params: "
            f"{count_parameters(model) / 1e6:.2f}M | lr: {base_lr:.3f} | warmup epochs: {warmup_epochs}")
        save_json(vars(args), out / "config.json")

    for epoch in range(start_epoch, args.epochs):
        model.train()
        loss_m, acc_m = AverageMeter(), AverageMeter()
        t0, cur_lr = time.time(), base_lr
        for it, ((x1, x2), _) in enumerate(loader):
            step = epoch * steps_per_epoch + it
            cur_lr = set_lr(optimizer, base_lr, cosine_with_warmup(step, total_steps, warmup_steps))
            x = torch.cat([x1, x2]).to(device, non_blocking=True)
            if device.type == "cuda":
                x = x.contiguous(memory_format=torch.channels_last)
            with amp.autocast():
                z = model(x)
            loss, acc = nt_xent(z, args.temperature)
            amp.step(loss, optimizer)
            loss_m.update(loss.item(), x1.size(0))
            acc_m.update(acc.item(), x1.size(0))
            if it % 100 == 0:
                ips = (it + 1) * x1.size(0) / (time.time() - t0)
                log(f"ep {epoch + 1}/{args.epochs} it {it}/{steps_per_epoch} loss {loss_m.avg:.4f} "
                    f"c-acc {acc_m.avg:.3f} lr {cur_lr:.4f} ({ips:.0f} img/s)")
        rec = {"epoch": epoch + 1, "loss": loss_m.avg, "contrastive_acc": acc_m.avg, "lr": cur_lr,
               "epoch_time_s": time.time() - t0}
        if epoch == 0 or (epoch + 1) % args.knn_every == 0 or epoch + 1 == args.epochs:
            rec["knn_acc"] = knn_accuracy(model.backbone, knn_tr, knn_te, device, NUM_CLASSES, amp, args.knn_k)
        history.append(rec)
        log(" | ".join(f"{k} {v:.4f}" if isinstance(v, float) else f"{k} {v}" for k, v in rec.items()))
        save_json(history, out / "history.json")
        atomic_torch_save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                           "scaler": amp.state_dict(), "epoch": epoch + 1, "history": history}, ckpt_path)

    atomic_torch_save({"backbone": model.backbone.state_dict(), "args": vars(args)}, out / "backbone.pt")
    save_json({"final_knn_acc": history[-1].get("knn_acc"), "final_loss": history[-1]["loss"],
               "epochs": args.epochs, "total_time_h": sum(h["epoch_time_s"] for h in history) / 3600,
               "env": env_info(device)}, out / "summary.json")
    log("done; encoder saved to", out / "backbone.pt")


if __name__ == "__main__":
    main()
