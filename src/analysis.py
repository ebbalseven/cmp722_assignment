"""Generate summary tables, LaTeX macros, and figures from completed runs.

    python -m src.analysis --runs runs/standard --to-report
"""
from __future__ import annotations

import argparse
import glob
import json
import shutil
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import patheffects
from matplotlib.colors import LinearSegmentedColormap

from .data import CLASSES, MEAN, STD, NpyImageDataset, prepare_data, simclr_transform

ROOT = Path(__file__).resolve().parents[1]

# Plot styling: color = initialization, dashed/hollow = linear probe, solid/filled = end-to-end.
INIT_COLOR = {"simclr": "#2a78d6", "imagenet": "#eb6834", "random": "#1baf7a"}
SUPERCLASS_COLOR = {"vehicle": "#6250d6", "animal": "#eda100"}
VEHICLES = {"airplane", "car", "ship", "truck"}
INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cde2fb", "#86b6ef", "#3987e5", "#1c5cab", "#0d366b"])

METHODS = {  # key: (label, init, protocol)
    "random_linear": ("Random init + linear probe", "random", "linear"),
    "scratch": ("From scratch (baseline)", "random", "full"),
    "simclr_linear": ("SimCLR + linear probe", "simclr", "linear"),
    "simclr_ft": ("SimCLR + fine-tune", "simclr", "full"),
    "imagenet_linear": ("ImageNet + linear probe", "imagenet", "linear"),
    "imagenet_ft": ("ImageNet + fine-tune", "imagenet", "full"),
}
FT_METHODS = ["scratch", "simclr_ft", "imagenet_ft"]
COL_W, FULL_W = 3.35, 7.0  # inches: one column / full width of a two-column page


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 6.6, "axes.titleweight": "bold",
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
        "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.5,
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 300,
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "axes.titlelocation": "left",
    })


def line_kw(method: str) -> dict:
    _, init, protocol = METHODS[method]
    c = INIT_COLOR[init]
    filled = protocol == "full"
    return dict(color=c, linestyle="-" if filled else (0, (4, 2)), marker="o" if filled else "s",
                markersize=4.5, markerfacecolor=c if filled else SURFACE, markeredgecolor=c if not filled else SURFACE,
                markeredgewidth=1.0 if not filled else 0.8, label=METHODS[method][0])


def save(fig, out_dir: Path, name: str):
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{name}.pdf", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(out_dir / f"{name}.png", bbox_inches="tight", pad_inches=0.02, dpi=200)
    plt.close(fig)


def load_results(runs: Path):
    """{method: {fraction: [metrics, ...]}} plus the run directories."""
    res = defaultdict(lambda: defaultdict(list))
    dirs = defaultdict(dict)
    for f in sorted(glob.glob(str(runs / "*" / "*" / "metrics.json"))):
        m = json.loads(Path(f).read_text(encoding="utf-8"))
        if m.get("method") not in METHODS:
            continue
        frac = float(m["fraction"])
        res[m["method"]][frac].append(m)
        dirs[m["method"]][(frac, m["seed"])] = Path(f).parent
    return res, dirs


def mean_std(values):
    v = np.asarray(values, dtype=float) * 100
    return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else 0.0, len(v)


def fkey(frac: float) -> str:
    return f"{frac:g}"


def write_tables(res, out_dir: Path, fractions, n_labels):
    rows, md = [], []
    head = "| Method | " + " | ".join(f"Acc @{n_labels[f]} labels | F1 @{n_labels[f]}" for f in fractions) + " |"
    md += [head, "|" + "---|" * (1 + 2 * len(fractions))]
    best = {}
    for f in fractions:
        for metric in ("accuracy", "macro_f1"):
            vals = [mean_std([m[metric] for m in res[k][f]])[0] for k in METHODS if res[k].get(f)]
            best[(f, metric)] = max(vals) if vals else None
    tex_rows = []
    for k, (label, _, protocol) in METHODS.items():
        if not res.get(k):
            continue
        cells_md, cells_tex = [], []
        for f in fractions:
            for metric in ("accuracy", "macro_f1"):
                runs = res[k].get(f, [])
                if not runs:
                    cells_md.append("–")
                    cells_tex.append("--")
                    continue
                mu, sd, n = mean_std([m[metric] for m in runs])
                rows.append(dict(method=k, fraction=f, n_labels=n_labels[f], metric=metric, mean=mu, std=sd, n_seeds=n))
                txt = f"{mu:.1f}" + (f" ± {sd:.1f}" if n > 1 else "")
                tex = f"{mu:.1f}" + (f"{{\\scriptsize$\\pm${sd:.1f}}}" if n > 1 else "")
                if best[(f, metric)] is not None and abs(mu - best[(f, metric)]) < 1e-9:
                    txt, tex = f"**{txt}**", f"\\textbf{{{tex}}}"
                cells_md.append(txt)
                cells_tex.append(tex)
        md.append(f"| {label} | " + " | ".join(cells_md) + " |")
        rule = "\\midrule\n" if k in ("simclr_linear", "imagenet_linear") else ""
        tex_rows.append(f"{rule}{label} & " + " & ".join(cells_tex) + " \\\\")

    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    with open(out_dir / "summary.csv", "w", encoding="utf-8") as fh:
        fh.write("method,fraction,n_labels,metric,mean,std,n_seeds\n")
        for r in rows:
            fh.write(f"{r['method']},{r['fraction']},{r['n_labels']},{r['metric']},{r['mean']:.3f},{r['std']:.3f},{r['n_seeds']}\n")

    cols = "l" + "cc" * len(fractions)
    header1 = " & ".join(f"\\multicolumn{{2}}{{c}}{{{n_labels[f]} labels ({100 * f:g}\\%)}}" for f in fractions)
    cmid = "".join(f"\\cmidrule(lr){{{2 + 2 * i}-{3 + 2 * i}}}" for i in range(len(fractions)))
    header2 = " & ".join(["Acc", "F1"] * len(fractions))
    tex = (f"\\begin{{tabular}}{{{cols}}}\n\\toprule\n & {header1} \\\\\n{cmid}\nMethod & {header2} \\\\\n\\midrule\n"
           + "\n".join(tex_rows) + "\n\\bottomrule\n\\end{tabular}\n")
    (out_dir / "results_table.tex").write_text(tex, encoding="utf-8")
    return rows


def write_macros(res, out_dir: Path, fractions, n_labels, runs: Path, cm_frac=None):
    defs = {}

    def d(key, val):
        defs[key] = val

    for k in METHODS:
        for f in fractions:
            if res[k].get(f):
                for metric, short in (("accuracy", "acc"), ("macro_f1", "f1")):
                    mu, sd, n = mean_std([m[metric] for m in res[k][f]])
                    d(f"{k}-{short}-{fkey(f)}", f"{mu:.1f}")
                    d(f"{k}-{short}std-{fkey(f)}", f"{sd:.1f}")
                if k != "scratch" and res["scratch"].get(f):
                    gain = mean_std([m["accuracy"] for m in res[k][f]])[0] - \
                        mean_std([m["accuracy"] for m in res["scratch"][f]])[0]
                    d(f"gain-{k}-{fkey(f)}", f"{gain:+.1f}")
    if cm_frac is not None:
        d("cm-fraction", f"{100 * cm_frac:g}")
        d("cm-labels", str(n_labels[cm_frac]))
    for f in fractions:
        d(f"labels-{fkey(f)}", str(n_labels[f]))
        d(f"perclass-{fkey(f)}", str(n_labels[f] // len(CLASSES)))
    hist_p, sum_p, cfg_p = runs / "simclr" / "history.json", runs / "simclr" / "summary.json", runs / "simclr" / "config.json"
    if hist_p.exists():
        hist = json.loads(hist_p.read_text(encoding="utf-8"))
        knn = [h for h in hist if "knn_acc" in h]
        d("simclr-epochs", str(hist[-1]["epoch"]))
        d("simclr-loss-final", f"{hist[-1]['loss']:.2f}")
        d("simclr-loss-first", f"{hist[0]['loss']:.2f}")
        if knn:
            d("simclr-knn-first", f"{100 * knn[0]['knn_acc']:.1f}")
            d("simclr-knn-final", f"{100 * knn[-1]['knn_acc']:.1f}")
        d("simclr-epoch-min", f"{np.median([h['epoch_time_s'] for h in hist]) / 60:.1f}")
    if sum_p.exists():
        s = json.loads(sum_p.read_text(encoding="utf-8"))
        d("simclr-hours", f"{s['total_time_h']:.1f}")
        d("hardware", s.get("env", {}).get("gpu", s.get("env", {}).get("device", "CPU")))
    if cfg_p.exists():
        c = json.loads(cfg_p.read_text(encoding="utf-8"))
        for key in ("batch_size", "temperature", "lr", "weight_decay", "warmup_epochs", "proj_hidden", "proj_dim"):
            d(f"simclr-{key.replace('_', '')}", f"{c[key]:g}" if isinstance(c[key], float) else str(c[key]))
    ft_cfgs = sorted(glob.glob(str(runs / "ft_*" / "*" / "config.json")))
    if ft_cfgs:
        c = json.loads(Path(ft_cfgs[0]).read_text(encoding="utf-8"))
        d("ft-epochs", str(c["epochs"]))
        d("ft-batchsize", str(c["batch_size"]))
        d("ft-steps", str(c["total_steps"]))
    times = [m.get("train_time_s", 0) for k in FT_METHODS for f in res[k] for m in res[k][f]]
    if times:
        d("ft-minutes", f"{np.mean(times) / 60:.0f}")

    lines = ["% Auto-generated by src/analysis.py -- do not edit by hand."]
    for key, val in sorted(defs.items()):
        val = str(val).replace("_", "\\_").replace("%", "\\%")
        lines.append(f"\\expandafter\\def\\csname res@{key}\\endcsname{{{val}}}")
    (out_dir / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return defs


def fig_label_efficiency(res, out_dir, fractions, n_labels):
    fig, ax = plt.subplots(figsize=(COL_W, 2.45))
    xs = [n_labels[f] for f in fractions]
    for k in METHODS:
        pts = [(n_labels[f], *mean_std([m["accuracy"] for m in res[k][f]])[:2]) for f in fractions if res[k].get(f)]
        if not pts:
            continue
        x, y, e = map(np.array, zip(*pts))
        ax.errorbar(x, y, yerr=e if e.any() else None, capsize=2, elinewidth=0.8, **line_kw(k))
    ax.set_xscale("log")
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{n}\n({100 * f:g}%)" for n, f in zip(xs, fractions)])
    ax.minorticks_off()
    ax.set_xlabel("labeled training images")
    ax.set_ylabel("test accuracy (%)")
    handles, labels = ax.get_legend_handles_labels()
    order = [k for k in ("random_linear", "simclr_linear", "imagenet_linear", "scratch", "simclr_ft", "imagenet_ft")
             if METHODS[k][0] in labels]
    hl = {lab: h for h, lab in zip(handles, labels)}
    ax.legend([hl[METHODS[k][0]] for k in order], [METHODS[k][0] for k in order], loc="upper center",
              bbox_to_anchor=(0.5, -0.32), ncol=2, handlelength=2.6, columnspacing=1.2)
    save(fig, out_dir, "label_efficiency")


def fig_simclr_curves(runs: Path, out_dir):
    p = runs / "simclr" / "history.json"
    if not p.exists():
        return
    hist = json.loads(p.read_text(encoding="utf-8"))
    ep = [h["epoch"] for h in hist]
    c = INIT_COLOR["simclr"]
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(COL_W, 1.6))
    a1.plot(ep, [h["loss"] for h in hist], color=c)
    a1.set_title("NT-Xent loss", fontsize=7.5)
    a1.set_xlabel("pretraining epoch")
    knn = [(h["epoch"], 100 * h["knn_acc"]) for h in hist if "knn_acc" in h]
    if knn:
        x, y = zip(*knn)
        a2.plot(x, y, color=c, marker="o", markersize=3.5, markeredgecolor=SURFACE, markeredgewidth=0.6)
        a2.annotate(f"{y[-1]:.1f}%", (x[-1], y[-1]), xytext=(-2, -9), textcoords="offset points",
                    ha="right", fontsize=6.5, color=INK)
    a2.set_title("kNN accuracy (%)", fontsize=7.5)
    a2.set_xlabel("pretraining epoch")
    fig.tight_layout(w_pad=1.2)
    save(fig, out_dir, "simclr_curves")


def fig_training_curves(dirs, out_dir, fractions, n_labels):
    show = [fractions[0], fractions[-1]] if len(fractions) > 1 else fractions
    fig, axes = plt.subplots(1, len(show), figsize=(COL_W, 1.75), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, f in zip(axes, show):
        for k in FT_METHODS:
            d = dirs.get(k, {}).get((f, 0))
            if d is None or not (d / "history.json").exists():
                continue
            h = json.loads((d / "history.json").read_text(encoding="utf-8"))
            kw = line_kw(k)
            kw.update(marker=None)
            ax.plot([r["epoch_equiv"] for r in h], [100 * r["test_acc"] for r in h], **kw)
        ax.set_title(f"{n_labels[f]} labels", fontsize=7.5)
    axes[0].set_ylabel("test accuracy (%)")
    fig.supxlabel("training progress (full-data-equivalent epochs)", fontsize=7.5, y=0.1)
    handles, labels = axes[-1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.07), handlelength=1.8,
                   columnspacing=1.0)
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.8)
    save(fig, out_dir, "training_curves")


def pick_fraction(dirs, fractions, preferred=0.1):
    ok = [f for f in fractions if all((f, 0) in dirs.get(k, {}) for k in FT_METHODS)]
    if not ok:
        return None
    return preferred if preferred in ok else ok[-1]


def fig_confusion(dirs, out_dir, frac, n_labels):
    if frac is None:
        return
    fig, axes = plt.subplots(1, 3, figsize=(FULL_W, 2.6))
    short = CLASSES
    for ax, k in zip(axes, FT_METHODS):
        m = json.loads((dirs[k][(frac, 0)] / "metrics.json").read_text(encoding="utf-8"))
        cm = np.asarray(m["confusion_matrix"], dtype=float)
        cm = 100 * cm / cm.sum(1, keepdims=True).clip(min=1)
        ax.imshow(cm, cmap=SEQ_BLUE, vmin=0, vmax=100)
        for i in range(cm.shape[0]):
            for j in range(cm.shape[1]):
                if cm[i, j] >= 0.5:
                    ax.text(j, i, f"{cm[i, j]:.0f}", ha="center", va="center", fontsize=5,
                            color=SURFACE if cm[i, j] > 55 else INK)
        ax.set_xticks(range(len(CLASSES)), short, rotation=90, fontsize=5.8)
        ax.set_yticks(range(len(CLASSES)), short if k == FT_METHODS[0] else [], fontsize=5.8)
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(f"{METHODS[k][0]}\naccuracy {100 * m['accuracy']:.1f}%", fontsize=7, loc="center")
        ax.set_xlabel("predicted", fontsize=6.5)
    axes[0].set_ylabel("true class", fontsize=6.5)
    fig.tight_layout(w_pad=0.6)
    save(fig, out_dir, "confusion")


def fig_per_class_f1(dirs, out_dir, frac):
    if frac is None:
        return
    fig, ax = plt.subplots(figsize=(COL_W, 2.3))
    ys = np.arange(len(CLASSES))
    offsets = {"scratch": -0.22, "simclr_ft": 0.0, "imagenet_ft": 0.22}
    order = None
    for k in FT_METHODS:
        m = json.loads((dirs[k][(frac, 0)] / "metrics.json").read_text(encoding="utf-8"))
        f1 = np.array([100 * m["per_class"][c]["f1"] for c in CLASSES])
        if order is None:
            order = np.argsort(f1)  # sort classes by baseline F1 (hardest at the bottom)
        kw = line_kw(k)
        ax.scatter(f1[order], ys + offsets[k], s=16, color=kw["color"], edgecolor=SURFACE, linewidth=0.6,
                   label=METHODS[k][0], zorder=3)
    ax.set_yticks(ys, [CLASSES[i] for i in order])
    ax.set_xlabel("per-class F1 (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, -0.42), ncol=3, handletextpad=0.2, columnspacing=0.9)
    save(fig, out_dir, "per_class_f1")


def fig_tsne(runs: Path, dirs, out_dir, n_per_class=150):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE

    panels = [("Random init", runs / "probe_random"),
              ("Scratch (supervised)", dirs.get("scratch", {}).get((1.0, 0))),
              ("SimCLR (frozen)", runs / "probe_simclr"),
              ("ImageNet (frozen)", runs / "probe_imagenet")]
    panels = [(t, p) for t, p in panels if p is not None and (Path(p) / "features_test.npy").exists()]
    if not panels:
        return
    fig, axes = plt.subplots(1, len(panels), figsize=(FULL_W, FULL_W / len(panels) + 0.25))
    axes = np.atleast_1d(axes)
    rng = np.random.default_rng(0)
    for ax, (title, p) in zip(axes, panels):
        x = np.load(Path(p) / "features_test.npy").astype(np.float32)
        y = np.load(Path(p) / "labels_test.npy").astype(int)
        idx = np.concatenate([rng.permutation(np.flatnonzero(y == c))[:n_per_class] for c in np.unique(y)])
        x, y = x[idx], y[idx]
        x = x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-8)
        x = PCA(n_components=min(50, x.shape[0] - 1, x.shape[1]), random_state=0).fit_transform(x)
        emb = TSNE(n_components=2, perplexity=min(30, len(x) // 4), init="pca", random_state=0).fit_transform(x)
        for sc in ("animal", "vehicle"):
            mask = np.array([(CLASSES[c] in VEHICLES) == (sc == "vehicle") for c in y])
            ax.scatter(emb[mask, 0], emb[mask, 1], s=2.5, color=SUPERCLASS_COLOR[sc], alpha=0.75, linewidth=0,
                       label=f"{sc} classes", rasterized=True)
        for c in np.unique(y):
            cx, cy = np.median(emb[y == c], axis=0)
            ax.text(cx, cy, CLASSES[c], fontsize=5.6, ha="center", va="center", color=INK,
                    path_effects=[patheffects.withStroke(linewidth=1.6, foreground=SURFACE)])
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_title(title, fontsize=7, loc="center")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, markerscale=3, handletextpad=0.2,
               bbox_to_anchor=(0.5, -0.02))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.1, wspace=0.06)
    save(fig, out_dir, "tsne")


def fig_augmentations(data_root, fake, out_dir, n=5):
    cache = prepare_data(data_root, fake)
    ds = NpyImageDataset(cache, "train")
    tf = simclr_transform(96)
    rng = np.random.default_rng(3)
    idx = rng.choice(len(ds), n, replace=False)
    mean, std = np.array(MEAN)[:, None, None], np.array(STD)[:, None, None]
    fig, axes = plt.subplots(3, n, figsize=(COL_W, COL_W * 3 / n + 0.15))
    import torch
    torch.manual_seed(0)
    for j, i in enumerate(idx):
        img, y = ds[i]
        views = [np.asarray(img)] + [np.clip((tf(img).numpy() * std + mean).transpose(1, 2, 0), 0, 1) for _ in range(2)]
        for r, v in enumerate(views):
            axes[r, j].imshow(v)
            axes[r, j].axis("off")
        axes[0, j].set_title(CLASSES[y], fontsize=6.5, fontweight="normal", loc="center")
    for r, lab in enumerate(["original", "view 1", "view 2"]):
        axes[r, 0].text(-0.08, 0.5, lab, transform=axes[r, 0].transAxes, rotation=90, ha="right", va="center",
                        fontsize=6.5, color=INK2)
    fig.subplots_adjust(wspace=0.04, hspace=0.06)
    save(fig, out_dir, "augmentations")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--runs", default="runs/standard")
    p.add_argument("--data-root", default="data")
    p.add_argument("--fake-data", action="store_true")
    p.add_argument("--to-report", action="store_true")
    p.add_argument("--report-dir", default=str(ROOT / "report"))
    p.add_argument("--cm-fraction", type=float, default=0.1, help="label fraction shown in confusion/per-class plots")
    args = p.parse_args(argv)
    style()
    runs = Path(args.runs)
    out = runs / "analysis"
    res, dirs = load_results(runs)
    if not res:
        raise SystemExit(f"no finished runs found under {runs}")
    fractions = sorted({f for k in res for f in res[k]})
    n_labels = {}
    for k in res:
        for f in res[k]:
            n_labels[f] = res[k][f][0]["n_train"]

    frac = pick_fraction(dirs, fractions, args.cm_fraction)
    write_tables(res, out, fractions, n_labels)
    write_macros(res, out, fractions, n_labels, runs, frac)
    fig_label_efficiency(res, out, fractions, n_labels)
    fig_simclr_curves(runs, out)
    fig_training_curves(dirs, out, fractions, n_labels)
    fig_confusion(dirs, out, frac, n_labels)
    fig_per_class_f1(dirs, out, frac)
    fig_tsne(runs, dirs, out)
    fig_augmentations(args.data_root, args.fake_data, out)

    print((out / "summary.md").read_text(encoding="utf-8"))
    print(f"[analysis] outputs in {out}")
    if args.to_report:
        rep = Path(args.report_dir)
        (rep / "figures").mkdir(parents=True, exist_ok=True)
        (rep / "generated").mkdir(parents=True, exist_ok=True)
        for f in out.glob("*.pdf"):
            shutil.copy(f, rep / "figures" / f.name)
        for name in ("results_table.tex", "numbers.tex"):
            shutil.copy(out / name, rep / "generated" / name)
        print(f"[analysis] copied figures and tables into {rep}")


if __name__ == "__main__":
    main()
