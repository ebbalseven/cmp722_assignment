"""Feature extraction, weighted kNN monitor, and classification metrics."""
from __future__ import annotations

import contextlib

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, precision_recall_fscore_support


@torch.no_grad()
def extract_features(backbone: torch.nn.Module, loader, device: torch.device, amp=None):
    """Extract (features [N, D], labels [N]) on CPU in eval mode."""
    was_training = backbone.training
    backbone.eval()
    feats, labels = [], []
    for x, y in loader:
        x = x.to(device, non_blocking=True)
        if device.type == "cuda":
            x = x.contiguous(memory_format=torch.channels_last)
        with amp.autocast() if amp is not None else contextlib.nullcontext():
            h = backbone(x)
        feats.append(h.float().cpu())
        labels.append(torch.as_tensor(y))
    backbone.train(was_training)
    return torch.cat(feats), torch.cat(labels)


@torch.no_grad()
def knn_predict(train_f: torch.Tensor, train_y: torch.Tensor, test_f: torch.Tensor, num_classes: int,
                k: int = 200, temperature: float = 0.1, chunk: int = 1024) -> torch.Tensor:
    """Cosine-similarity weighted k-NN (Wu et al., 2018)."""
    train_f = F.normalize(train_f, dim=1)
    test_f = F.normalize(test_f, dim=1)
    k = min(k, train_f.size(0))
    preds = []
    for i in range(0, test_f.size(0), chunk):
        sim = test_f[i:i + chunk] @ train_f.T
        w, idx = sim.topk(k, dim=1)
        w = (w / temperature).exp()
        votes = torch.zeros(sim.size(0), num_classes)
        votes.scatter_add_(1, train_y[idx], w)
        preds.append(votes.argmax(1))
    return torch.cat(preds)


def knn_accuracy(backbone, train_loader, test_loader, device, num_classes: int, amp=None, k: int = 200) -> float:
    tr_f, tr_y = extract_features(backbone, train_loader, device, amp)
    te_f, te_y = extract_features(backbone, test_loader, device, amp)
    pred = knn_predict(tr_f, tr_y, te_f, num_classes, k=k)
    return float((pred == te_y).float().mean())


def classification_metrics(y_true, y_pred, class_names) -> dict:
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    labels = list(range(len(class_names)))
    p, r, f1, support = precision_recall_fscore_support(y_true, y_pred, labels=labels, zero_division=0)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": float(f1.mean()),
        "macro_precision": float(p.mean()),
        "macro_recall": float(r.mean()),
        "per_class": {
            name: {"precision": float(p[i]), "recall": float(r[i]), "f1": float(f1[i]), "support": int(support[i])}
            for i, name in enumerate(class_names)
        },
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=labels).tolist(),
    }
