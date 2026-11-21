# Detecting Abnormal Chest X-Rays with PCA and the Multivariate Normal Distribution

DS5020 Final Project, Fall 2026 (Dr. Fatema Nafa). Team: Achintya Shah, Tanay Mihani, Pratham Pise.

We fit PCA and a multivariate normal distribution to **normal** PneumoniaMNIST chest X-rays only. A scan is flagged when its squared Mahalanobis distance is larger than the chi-squared quantile. We wrote the method from scratch in NumPy (`src/methods.py`). Library routines from NumPy, SciPy and scikit-learn are used only to check our answers. The one exception is the chi-squared quantile, which we take from `scipy.stats.chi2.ppf` in place of a chi-squared table.

## Reports

| File | Contents |
|---|---|
| `docs/iteration2_report.pdf` | Iteration 2, the math foundation: notation, definitions, assumptions, derivations, Iteration 2 math questions, the algorithm, the data description and the simulation check |
| `docs/iteration3_report.pdf` | Iteration 3: small worked example, from-scratch implementation, simulation test, real-data verification, assumption checks, Iteration 3 math questions and the verification table |
| `docs/project_plan.xlsx` | Project plan: task table, timeline, effort split and contributions |

Overleaf projects (read-only): [Iteration 2](https://www.overleaf.com/project/6af8b730c678325bec86b31f/share#4c17fbceb622645123fbebe0a51cac4814e760217e24dfe2) and [Iteration 3](https://www.overleaf.com/project/6aff6cd84f78e5f8a55128c2/share#097db751d6f404bc85ea002313b3fb400acb029c4d1cb843).

## Setup

You need Python 3.10 or newer.

```bash
git clone https://github.com/tanaymihani/Detecting-Abnormal-Chest-X-Rays.git
cd Detecting-Abnormal-Chest-X-Rays
pip install -r requirements.txt
```

The data are not in Git. `src/load_data.py` downloads `data/pneumoniamnist.npz` (MedMNIST v2, 28 x 28) from Zenodo the first time it runs. If the download fails, download `pneumoniamnist.npz` by hand from https://zenodo.org/records/10519652 and save it as `data/pneumoniamnist.npz`.

## How to run each script (from the repository root)

| Command | What it does | Writes |
|---|---|---|
| `python src/load_data.py` | downloads and describes the data (Iteration 2) | `docs/generated/real_data.tex`, `figures/real_samples.pdf`, `figures/real_mean_hist.pdf` |
| `python src/small_example.py` | the 4-point example, step by step with exact fractions (Iteration 3) | `docs/generated/small_results.tex`, `docs/generated/verif_small.tex` |
| `python src/check_simulation.py` | the simulation check (Iteration 2), and the simulation test with the error against n and the stress tests (Iteration 3) | `docs/generated/sim*.tex`, `docs/generated/verif_sim.tex`, `figures/sim*.pdf` |
| `python src/run_real.py` | real data: PCA and the normal model, library comparison, assumption checks (Iteration 3, under a minute) | `docs/generated/real_*.tex`, `docs/generated/verif_real.tex`, `figures/real_*.pdf` |

We keep the printed output of each script next to its numbers, for example:

```bash
python src/run_real.py > docs/generated/run_real_output.txt
```

`run_real.py` has these options:
- `--kmax 100`: eigenpairs computed by power iteration
- `--target 0.90`: explained-variance rule for choosing k
- `--tol 1e-12`: power-iteration stopping rule
- `--max-iter 50000`: iteration cap per component

## Building the reports

We typed both reports in LaTeX in Overleaf, one Overleaf project per iteration, and their PDFs are in `docs/`. Every simulation and real-data number in them is read from `docs/generated/*.tex`, which the scripts write. The exact fractions of the worked example are copied from the printed output of `src/small_example.py`, which checks them.

Each Overleaf project holds the report's `.tex` file in one folder with `common/`, `generated/` and `figures/`, and sets `\newcommand{\figdir}{figures/}` above `\input{common/preamble}`. To build the reports from this repository instead, run the scripts first, then compile with LaTeX in `docs/` (run each command twice so the references resolve):

```bash
cd docs
pdflatex iteration2_report.tex
pdflatex iteration3_report.tex
```

## Files

- `src/methods.py`: one `my_*` function per algorithm step, with the equation in the comment above each function.
- `src/simulate.py`: `simulate_normal` and `simulate_images` take the sample size and the seed, and return the data together with the true parameters. `simulate_attacks` and `simulate_t` draw extra data (attacks, heavy-tailed data) from given parameters.
- `src/utils.py`: the course `report()` helper, which prints every comparison in the same format, and the writer for the report numbers.
- `docs/common/`: the LaTeX preamble and the reference list shared by both reports.
- `docs/generated/`: the numbers, tables and printed outputs written by the scripts.
