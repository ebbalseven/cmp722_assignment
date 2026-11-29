"""Frozen linear probe evaluation.

Extracts train and test features once without augmentation, then fits an L2-regularized
multinomial logistic regression on standardized features for each (fraction, seed).
Regularization strength C is selected via stratified 3-fold CV on the training subset.

    python -m src.linear_probe --init simclr --simclr-ckpt runs/standard/simclr/backbone.pt \
        --out runs/standard/probe_simclr --fractions 0.02 0.1 1.0 --seeds 0 1 2
"""
from __future__ import annotations

import argparse
import time
import warnings
from pathlib import Path

import numpy as np
import torch
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .data import CLASSES, NpyImageDataset, balanced_subset, eval_transform, make_loader, prepare_data
from .evaluation import classification_metrics, extract_features
from .models import build_backbone
from .utils import Amp, Logger, default_workers, env_info, get_device, save_json, set_seed

METHOD_NAME = {"random": "random_linear", "simclr": "simclr_linear", "imagenet": "imagenet_linear"}
C_GRID = (1e-3, 1e-2, 1e-1, 1.0, 10.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--init", choices=["random", "simclr", "imagenet"], required=True)
    p.add_argument("--simclr-ckpt", default=None)
    p.add_argument("--imagenet-weights-path", default=None)
    p.add_argument("--fractions", type=float, nargs="+", default=[0.02, 0.1, 1.0])
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--img-size", type=int, default=96)
    p.add_argument("--workers", type=int, default=default_workers())
    p.add_argument("--device", default="auto")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--data-root", default="data")
    p.add_argument("--fake-data", action="store_true")
    p.add_argument("--out", required=True)
    return p.parse_args(argv)


def fit_logreg(x: np.ndarray, y: np.ndarray, seed: int):
    n_splits = int(min(3, np.bincount(y).min()))
    best_c, cv_scores = C_GRID[len(C_GRID) // 2], {}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=ConvergenceWarning)
        if n_splits >= 2:
            cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            for c in C_GRID:
                pipe = make_pipeline(StandardScaler(), LogisticRegression(C=c, max_iter=2000))
                cv_scores[c] = float(cross_val_score(pipe, x, y, cv=cv).mean())
            best_c = max(cv_scores, key=cv_scores.get)
        clf = make_pipeline(StandardScaler(), LogisticRegression(C=best_c, max_iter=5000)).fit(x, y)
    return clf, best_c, cv_scores


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = Logger(out / "log.txt")
    todo = [(f, s) for f in args.fractions for s in args.seeds if not (out / f"frac{f}_seed{s}" / "metrics.json").exists()]
    if not todo:
        print(f"[skip] {out} already finished")
        return

    set_seed(0)  # keep random-init reference weights fixed across runs
    device = get_device(args.device)
    amp = Amp(device, not args.no_amp)
    cache = prepare_data(args.data_root, args.fake_data)
    backbone = build_backbone(args.init, args.simclr_ckpt, args.imagenet_weights_path).to(device)
    if device.type == "cuda":
        backbone = backbone.to(memory_format=torch.channels_last)

    t0 = time.time()
    tf = eval_transform(args.img_size)
    tr_f, tr_y = extract_features(backbone, make_loader(NpyImageDataset(cache, "train", transform=tf), 256, False,
                                                        args.workers, device), device, amp)
    te_f, te_y = extract_features(backbone, make_loader(NpyImageDataset(cache, "test", transform=tf), 256, False,
                                                        args.workers, device), device, amp)
    tr_f, tr_y, te_f, te_y = tr_f.numpy(), tr_y.numpy(), te_f.numpy(), te_y.numpy()
    np.save(out / "features_test.npy", te_f.astype(np.float16))
    np.save(out / "labels_test.npy", te_y.astype(np.int16))
    log(f"{METHOD_NAME[args.init]}: extracted features {tr_f.shape} / {te_f.shape} in {time.time() - t0:.0f}s")

    for fraction, seed in todo:
        t1 = time.time()
        idx = balanced_subset(tr_y, fraction, seed)
        clf, best_c, cv_scores = fit_logreg(tr_f[idx], tr_y[idx], seed)
        preds = clf.predict(te_f)
        metrics = classification_metrics(te_y, preds, CLASSES)
        metrics.update(method=METHOD_NAME[args.init], fraction=fraction, seed=seed, n_train=int(len(idx)),
                       best_C=best_c, cv_scores={str(k): v for k, v in cv_scores.items()},
                       train_time_s=time.time() - t1)
        run = out / f"frac{fraction}_seed{seed}"
        save_json(dict(vars(args), method=METHOD_NAME[args.init], fraction=fraction, seed=seed,
                       env=env_info(device)), run / "config.json")
        np.save(run / "preds_test.npy", preds.astype(np.int16))
        save_json(metrics, run / "metrics.json")
        log(f"fraction {fraction} seed {seed} (n={len(idx)}, C={best_c}): acc {metrics['accuracy']:.4f} "
            f"macro-F1 {metrics['macro_f1']:.4f}")


if __name__ == "__main__":
    main()
