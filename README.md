# Detecting Abnormal Chest X-Rays with PCA and the Multivariate Normal Distribution

DS5020 Final Project, Fall 2026 (Dr. Fatema Nafa). Team: Achintya Shah, Tanay Mihani, Pratham Pise.

We fit PCA and a multivariate normal distribution to **normal** PneumoniaMNIST chest X-rays only. A scan is flagged when its squared Mahalanobis distance is larger than the chi-squared quantile. We wrote the method from scratch in NumPy (`src/methods.py`). Library routines from NumPy, SciPy and scikit-learn are used only to check our answers. The one exception is the chi-squared quantile, which we take from `scipy.stats.chi2.ppf` in place of a chi-squared table.

## Reports

| File | Contents |
|---|---|
| `docs/iteration2_report.pdf` | Iteration 2, the math foundation: notation, definitions, assumptions, derivations, Iteration 2 math questions, the algorithm, the data description and the simulation check |
| `docs/project_plan.xlsx` | Project plan: task table, timeline, effort split and contributions |

The Iteration 3 report (worked example, implementation and verification) is added in Iteration 3.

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
| `python src/check_simulation.py` | the simulation check: both simulations, the error against n and the heavy-tailed check | `docs/generated/sim*.tex`, `docs/generated/verif_sim.tex`, `figures/sim*.pdf` |

In Iteration 3 we add `src/small_example.py` (the 4-point example) and `src/run_real.py` (the real data and the library comparison).

We keep the printed output of each script next to its numbers, for example:

```bash
python src/check_simulation.py > docs/generated/check_simulation_output.txt
```

## Building the report

We typed the Iteration 2 report in LaTeX in our Overleaf project for Iteration 2, and its PDF is in `docs/`. Every simulation and real-data number in it is read from `docs/generated/*.tex`, which the scripts write, so none of them is typed by hand.

The Overleaf project holds `iteration2_report.tex` in one folder with `common/`, `generated/` and `figures/`, and sets `\newcommand{\figdir}{figures/}` above `\input{common/preamble}`. To build the report from this repository instead, run the scripts first, then compile with LaTeX in `docs/` (run the command twice so the references resolve):

```bash
cd docs
pdflatex iteration2_report.tex
```

## Files

- `src/methods.py`: one `my_*` function per algorithm step, with the equation in the comment above each function.
- `src/simulate.py`: `simulate_normal` and `simulate_images` take the sample size and the seed, and return the data together with the true parameters. `simulate_attacks` and `simulate_t` draw extra data (attacks, heavy-tailed data) from given parameters.
- `src/utils.py`: the course `report()` helper, which prints every comparison in the same format, and the writer for the report numbers.
- `docs/common/`: the LaTeX preamble and the reference list (shared with the Iteration 3 report).
- `docs/generated/`: the numbers, tables and printed outputs written by the scripts.
