# Self-Supervised Learning on STL-10

CMP722 Advanced Computer Vision | Ege Berke Balseven (N26220131)

This repo compares training a ResNet-18 from scratch against SimCLR self-supervised pretraining on STL-10 and supervised transfer learning from ImageNet. All methods are evaluated across three label budgets (100, 500, and 5,000 labeled images) using both frozen linear probes and end-to-end fine-tuning. Pretrained models use a smaller backbone learning rate during fine-tuning.

[Report (PDF)](report/cmp722_assignment_report.pdf) | [Summary CSV](results/summary.csv)

## Setup

Requires Python 3.10+. If you are running on a GPU, install the PyTorch build matching your CUDA version first.

```bash
python -m venv .venv
```

Activate the virtual environment (`.venv\Scripts\activate` on Windows, `source .venv/bin/activate` on Linux/macOS) and install the packages:

```bash
python -m pip install -r requirements.txt
```

STL-10 and the torchvision ImageNet weights are downloaded automatically on the first run. Expect around 9 GB of disk space for the dataset cache plus room for run outputs.

## Running experiments

From the repository root:

```bash
python run_experiments.py --preset smoke --device cpu --workers 0
python run_experiments.py --preset standard --no-report
```

The `smoke` preset runs a quick sanity check on synthetic images (it still loads the ImageNet weights). The `standard` preset reproduces the setup in the report and took about 4.5 hours on a single RTX 3080, including 100 epochs of SimCLR pretraining and all downstream runs.

Two other presets are available: `quick` (30 SimCLR epochs) and `full` (200 SimCLR epochs, 3 fine-tuning seeds). Pass `--no-report` if you do not want to overwrite the figures and tables inside `report/`.

```bash
python run_experiments.py --preset quick --no-report
```

Re-running the same command skips finished runs, and SimCLR resumes from its last checkpoint if interrupted. If you change hyperparameters, point `--runs-dir` to a new folder so earlier results are not reused. If you hit GPU memory limits during pretraining, lower the batch size with `--simclr-batch-size 128`.

## Results

STL-10 test accuracy (%) from the `standard` run:

| Method | 100 labels | 500 labels | 5,000 labels |
|---|---:|---:|---:|
| Random + linear probe | 26.7 | 32.0 | 41.4 |
| From scratch | 28.8 | 46.0 | 73.5 |
| SimCLR + linear probe | 68.1 | 74.2 | 81.2 |
| SimCLR + fine-tuning | 67.5 | 75.4 | 84.8 |
| ImageNet + linear probe | 77.7 | 85.2 | 88.7 |
| ImageNet + fine-tuning | 70.7 | 77.9 | 82.9 |

SimCLR gives the largest boost in the low-label regimes. Frozen ImageNet features get the highest overall accuracy, whereas full fine-tuning of ImageNet weights drops noticeably under the shared schedule. Linear probes are averaged over 3 subset seeds; end-to-end runs use 1 seed. Test accuracy is logged during training for plotting curves, not for checkpoint selection.

## Structure

- `src/`: data loading, models, SimCLR pretraining, linear probe, fine-tuning, and plotting scripts.
- `run_experiments.py`: main pipeline script and presets.
- `results/`: summary CSV/Markdown tables, SimCLR training history, and pipeline log.
- `report/`: LaTeX source, figures, and compiled PDF.

New runs write into `runs/`. Checkpoints and saved feature arrays are excluded from git because of file size; running the pipeline recreates them. To regenerate tables and plots from a completed run:

```bash
python -m src.analysis --runs runs/standard --data-root data
```

## Compiling the report

Everything needed for the PDF is inside `report/`:

```bash
cd report
pdflatex report.tex
pdflatex report.tex
```

You can also upload `report/` directly to Overleaf and build `report.tex` with pdfLaTeX.
