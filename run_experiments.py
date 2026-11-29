"""Run all experiment stages end to end (finished runs are skipped).

    python run_experiments.py --preset smoke      # quick sanity check on synthetic data
    python run_experiments.py --preset quick      # shorter real run (30 SimCLR epochs)
    python run_experiments.py --preset standard   # setup used in the report (~4.5 h on RTX 3080)
    python run_experiments.py --preset full       # 200-epoch SimCLR + 3 fine-tuning seeds

Stages: probe_baselines -> finetune_baselines -> simclr -> probe_simclr -> finetune_simclr -> analysis
Use --only to run specific stages (e.g. --only simclr or --only analysis).
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent

PRESETS = {
    "smoke": dict(fake=True, simclr_epochs=3, simclr_bs=64, warmup=1, knn_every=1, ft_epochs=4, ft_bs=32,
                  fractions=[0.02, 0.1, 1.0], ft_seeds=[0], probe_seeds=[0, 1], n_evals=4),
    "quick": dict(fake=False, simclr_epochs=30, simclr_bs=256, warmup=3, knn_every=3, ft_epochs=30, ft_bs=128,
                  fractions=[0.02, 0.1, 1.0], ft_seeds=[0], probe_seeds=[0, 1, 2], n_evals=15),
    "standard": dict(fake=False, simclr_epochs=100, simclr_bs=256, warmup=10, knn_every=5, ft_epochs=100,
                     ft_bs=128, fractions=[0.02, 0.1, 1.0], ft_seeds=[0], probe_seeds=[0, 1, 2], n_evals=20),
    "full": dict(fake=False, simclr_epochs=200, simclr_bs=256, warmup=10, knn_every=5, ft_epochs=100,
                 ft_bs=128, fractions=[0.02, 0.1, 1.0], ft_seeds=[0, 1, 2], probe_seeds=[0, 1, 2], n_evals=20),
}

# Fine-tuning learning rates by initialization
FT_HPARAMS = {
    "random": dict(lr=0.1, head_lr_mult=1.0),
    "simclr": dict(lr=0.01, head_lr_mult=10.0),
    "imagenet": dict(lr=0.01, head_lr_mult=10.0),
}
STAGES = ["probe_baselines", "finetune_baselines", "simclr", "probe_simclr", "finetune_simclr", "analysis"]


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--preset", choices=PRESETS, default="standard")
    p.add_argument("--only", nargs="+", choices=STAGES, default=STAGES)
    p.add_argument("--runs-dir", default=str(ROOT / "runs"))
    p.add_argument("--data-root", default=str(ROOT / "data"))
    p.add_argument("--workers", type=int, default=None, help="DataLoader workers (default: min(8, CPUs-1))")
    p.add_argument("--device", default="auto", help="auto | cuda | cpu | mps")
    p.add_argument("--simclr-batch-size", type=int, default=None, help="lower if GPU runs out of memory")
    p.add_argument("--simclr-epochs", type=int, default=None)
    p.add_argument("--imagenet-weights-path", default=None, help="local resnet18 ImageNet .pth (if offline)")
    p.add_argument("--no-amp", action="store_true")
    p.add_argument("--no-report", action="store_true", help="do not copy figures/tables into report/")
    return p.parse_args()


def run(cmd: list[str], log) -> None:
    log("$ " + " ".join(cmd))
    t0 = time.time()
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8")
    res = subprocess.run([sys.executable, *cmd], cwd=ROOT, env=env)
    if res.returncode != 0:
        log(f"FAILED (exit code {res.returncode}). Fix the error above and re-run; finished runs will be skipped.")
        sys.exit(res.returncode)
    log(f"finished in {(time.time() - t0) / 60:.1f} min")


def main():
    a = parse_args()
    cfg = PRESETS[a.preset]
    if a.simclr_epochs:
        cfg["simclr_epochs"] = a.simclr_epochs
    a.data_root = str(Path(a.data_root).resolve())
    out = Path(a.runs_dir).resolve() / a.preset
    out.mkdir(parents=True, exist_ok=True)

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        with open(out / "pipeline_log.txt", "a", encoding="utf-8") as f:
            f.write(line + "\n")

    common = ["--data-root", a.data_root, "--device", a.device]
    if a.workers is not None:
        common += ["--workers", str(a.workers)]
    if cfg["fake"]:
        common.append("--fake-data")
    if a.no_amp:
        common.append("--no-amp")
    imagenet = ["--imagenet-weights-path", str(Path(a.imagenet_weights_path).resolve())] \
        if a.imagenet_weights_path else []
    simclr_ckpt = str(out / "simclr" / "backbone.pt")
    fracs = [str(f) for f in cfg["fractions"]]

    log(f"preset={a.preset} stages={a.only}")
    if not cfg["fake"]:
        sys.path.insert(0, str(ROOT))
        from src.data import prepare_data
        prepare_data(a.data_root)

    def probe(init, extra=()):
        run(["-m", "src.linear_probe", "--init", init, "--out", str(out / f"probe_{init}"),
             "--fractions", *fracs, "--seeds", *map(str, cfg["probe_seeds"]), *common, *extra], log)

    def finetune(init, extra=()):
        hp = FT_HPARAMS[init]
        for frac in cfg["fractions"]:
            for seed in cfg["ft_seeds"]:
                run_dir = out / f"ft_{init}" / f"frac{frac}_seed{seed}"
                if (run_dir / "metrics.json").exists():
                    log(f"[skip] {run_dir}")
                    continue
                run(["-m", "src.finetune", "--init", init, "--fraction", str(frac), "--seed", str(seed),
                     "--epochs", str(cfg["ft_epochs"]), "--batch-size", str(cfg["ft_bs"]),
                     "--lr", str(hp["lr"]), "--head-lr-mult", str(hp["head_lr_mult"]),
                     "--n-evals", str(cfg["n_evals"]), "--out", str(run_dir), *common, *extra], log)

    if "probe_baselines" in a.only:
        probe("random")
        probe("imagenet", imagenet)
    if "finetune_baselines" in a.only:
        finetune("random")
        finetune("imagenet", imagenet)
    if "simclr" in a.only:
        run(["-m", "src.pretrain_simclr", "--out", str(out / "simclr"), "--epochs", str(cfg["simclr_epochs"]),
             "--batch-size", str(a.simclr_batch_size or cfg["simclr_bs"]), "--warmup-epochs", str(cfg["warmup"]),
             "--knn-every", str(cfg["knn_every"]), *common], log)
    if "probe_simclr" in a.only:
        probe("simclr", ["--simclr-ckpt", simclr_ckpt])
    if "finetune_simclr" in a.only:
        finetune("simclr", ["--simclr-ckpt", simclr_ckpt])
    if "analysis" in a.only:
        cmd = ["-m", "src.analysis", "--runs", str(out), "--data-root", a.data_root]
        if cfg["fake"]:
            cmd.append("--fake-data")
        if not a.no_report and not cfg["fake"]:
            cmd.append("--to-report")
        run(cmd, log)
    log("all requested stages finished")


if __name__ == "__main__":
    main()
