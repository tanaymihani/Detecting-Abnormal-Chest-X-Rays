# Detecting Abnormal Chest X-Rays with PCA and the Multivariate Normal Distribution

DS5020 Final Project, Fall 2026 (Dr. Fatema Nafa), Khoury College of Computer Sciences, Northeastern University. Team 17: Achintya Shah, Tanay Mihani, Prathmesh Pise.

We fit PCA and a multivariate normal distribution to **normal** PneumoniaMNIST chest X-rays only. A scan is flagged when its squared Mahalanobis distance is larger than the chi-squared quantile. We wrote the method from scratch in NumPy (`src/methods.py`). Library routines from NumPy, SciPy and scikit-learn are used only to check our answers and for the statistical tests of the assumption checks. The method itself uses one library value, the chi-squared quantile, which we take from `scipy.stats.chi2.ppf` in place of a printed table.

## What we found

Our question was: can a model learn what a normal chest X-ray looks like from normal scans only, and then flag the scans it cannot explain? The short answer is "partly": the math and the code hold up, but real X-rays break the model's assumptions.

- **The code is correct.** On simulated data where we know the true answer, the estimates land within sampling error and their errors shrink like 1/&radic;n (fitted slope -0.490, theory -0.5). On the real data our eigenvectors agree with NumPy to 1.5 &times; 10<sup>-11</sup>.
- **The promise breaks.** With k = 43 components (0.901 of the variance) and &alpha; = 0.05, the model promises that about one healthy scan in twenty gets flagged; Hotelling's correction for small samples predicts 0.0776. On the 369 held-out normal scans the false-alarm rate is 0.3062, about three in ten. The scores have heavy tails (assumption A2) and the official test split is shifted from the training split (A4).
- **Detection is weak on raw pixels.** The AUC for pneumonia against normal scans is 0.530, where 0.5 means guessing. The biggest components describe exposure and position, not the lungs (A5). Standardising each image first raises the AUC to 0.765.
- **The five assigned questions** (Section 6 of the final report) add a few more answers. A Gaussian on all 784 raw pixels flags every held-out scan, so reducing the dimension first is necessary. Choosing k on the validation split picks k = 20 (test AUC 0.585). And a screening threshold that catches about 88% of pneumonia scans leaves only 27% of normal scans unflagged.

The final report tells the whole story, and the slides and the demo show it in ten minutes.

## Final deliverables and reports

| File | Contents |
|---|---|
| `docs/final_report.pdf` | Final technical report, in the course's technical report template: problem and data, background, methodology (formulation, assumptions, program design, algorithm, parameters, validation), results, the answers to the five questions our team was assigned, conclusions and each member's contributions |
| `docs/final_report.tex`, `docs/references.bib` | Its LaTeX source and reference list |
| `docs/final_presentation.pptx` | Slides of our final presentation on 2 December 2026, with two appendix slides (the simulations and the eigen-images) |
| `src/demo.py` | The demo we ran live in the presentation (see below) |
| `src/report_questions.py` | The numbers behind the five assigned questions of the final report |
| `docs/iteration2_report.pdf` | Iteration 2, the math foundation: notation, definitions, assumptions, derivations, Iteration 2 math questions, the algorithm, the data description and the simulation check |
| `docs/iteration3_report.pdf` | Iteration 3: small worked example, from-scratch implementation, simulation test, real-data verification, assumption checks, Iteration 3 math questions and the verification table |
| `docs/project_plan.xlsx` | Project plan: task table, timeline, effort split and contributions, including the final phase |

Overleaf projects (read-only): [final report](https://www.overleaf.com/project/6b13089c8d7a6b94cc0f2e42/share#e60ea4d074bc033608d4787b3c83ad047d74d0ef6b6ed98b), [Iteration 2](https://www.overleaf.com/project/6af8b730c678325bec86b31f/share#4c17fbceb622645123fbebe0a51cac4814e760217e24dfe2) and [Iteration 3](https://www.overleaf.com/project/6aff6cd84f78e5f8a55128c2/share#097db751d6f404bc85ea002313b3fb400acb029c4d1cb843).

## Setup

You need Python 3.10 or newer. We tested with Python 3.11 and numpy 2.4.6, scipy 1.17.1, matplotlib 3.11.2 and scikit-learn 1.9.1 (what `pip install -r requirements.txt` installed on Python 3.11 in December 2026). A brand-new environment made from `requirements.txt` runs every script and reproduces every number.

```bash
git clone https://github.com/tanaymihani/Detecting-Abnormal-Chest-X-Rays.git
cd Detecting-Abnormal-Chest-X-Rays
pip install -r requirements.txt
```

## Data

- **What:** PneumoniaMNIST, part of MedMNIST v2 (Yang et al., *Scientific Data* 10, 41, 2023). It holds 5856 paediatric chest X-rays from Kermany et al. (*Cell* 172, 2018), resized to 28 x 28 grey levels, with a label per image (0 = normal, 1 = pneumonia).
- **Splits:** fixed by the dataset. Train 4708 (1214 normal, 3494 pneumonia), validation 524 (135, 389), test 624 (234, 390).
- **Source and license:** the MedMNIST+ v3.0 release on Zenodo, https://doi.org/10.5281/zenodo.10519652, file `pneumoniamnist.npz` (4.2 MB), license CC BY 4.0.
- **Download:** the data are not in Git. `src/load_data.py` downloads `data/pneumoniamnist.npz` the first time any script needs it, so no manual step is needed. If the download fails, download `pneumoniamnist.npz` by hand from https://zenodo.org/records/10519652 and save it as `data/pneumoniamnist.npz`.
- **How we use it:** we fit on the 1213 normal training scans (one exact duplicate removed). False alarms are measured on the 369 held-out normal scans (validation and test) and detection on the 390 test pneumonia scans. No pneumonia scan is used for fitting.

## The demo (about 7 seconds)

```bash
python src/demo.py                    # alpha = 0.05 and k = 5, 20, 43, 100
python src/demo.py --alpha 0.01       # a stricter threshold
python src/demo.py --k 10 43 100      # other values of k
```

It only prints, in two parts. Part 1 is the 4-point example: the new points (3, 3) and (3, 1) are both 1.414 from the mean, but their squared Mahalanobis distances are 2.667 and 8.000, so only (3, 1) passes the threshold of 5.99 and gets flagged. The data are stretched along (1, 1), so a step along that stretch counts for little and a step across it counts for a lot. Part 2 fits the detector on the 1213 normal training X-rays and prints, for each k, the variance kept, the false-alarm rate on the 369 held-out normal scans and the AUC on the test split:

```
     k  variance kept  false alarms  promised    AUC
     5          0.557        0.0949      0.05  0.472
    20          0.823        0.1951      0.05  0.585
    43          0.901        0.3062      0.05  0.530
   100          0.954        0.3496      0.05  0.488
```

With `--alpha 0.01` the false-alarm rate at k = 43 is still 0.2033: a stricter threshold does not fix it, because the problem is the shape of the data, not the setting. These are the same numbers as `docs/generated/real_k_table.tex` and `docs/generated/real_far_table.tex`, which `src/run_real.py` writes.

## How to reproduce every result (from the repository root)

Run the scripts in this order. Each one writes its numbers to `docs/generated/*.tex` and its figures to `figures/`, and the reports read those files, so every simulation and real-data number in them comes from the code. The seeds are fixed, so the numbers repeat exactly; only the printed run times change.

| Command | What it does | Writes |
|---|---|---|
| `python src/load_data.py` | downloads and describes the data (Iteration 2) | `docs/generated/real_data.tex`, `figures/real_samples.pdf`, `figures/real_mean_hist.pdf` |
| `python src/small_example.py` | the 4-point example, step by step with exact fractions (Iteration 3) | `docs/generated/small_results.tex`, `docs/generated/verif_small.tex` |
| `python src/check_simulation.py` | the simulation check (Iteration 2), and the simulation test with the error against n and the stress tests (Iteration 3) | `docs/generated/sim*.tex`, `docs/generated/verif_sim.tex`, `figures/sim*.pdf` |
| `python src/run_real.py` | real data: PCA and the normal model, library comparison, assumption checks, k and the per-image transform (under a minute) | the other `docs/generated/real_*.tex` files, `docs/generated/verif_real.tex`, the other `figures/real_*.pdf` files |
| `python src/report_questions.py` | the five assigned questions of the final report (under a minute; run it after `run_real.py`, whose numbers it checks) | `docs/generated/final_questions.tex`, `docs/generated/final_k_val_table.tex`, `figures/final_score_overlap.pdf` |
| `python src/demo.py` | the presentation demo: the 4-point example and the real X-rays for a few values of k (about 7 seconds) | nothing (it only prints) |

We keep the printed output of each script next to its numbers, for example:

```bash
python src/run_real.py > docs/generated/run_real_output.txt
```

## Parameters, in one place

Every parameter is set in `src/config.py`, and the scripts import it from there; `src/run_real.py` also takes `--kmax`, `--target`, `--tol` and `--max-iter` on the command line (their defaults come from `config.py`), and `src/demo.py` takes `--alpha` and `--k`.

| Parameter (name in `config.py`) | Value |
|---|---|
| Explained-variance target for k (`TARGET`) | 0.90, which gives k = 43 |
| Eigenpairs computed (`KMAX`) | 100 |
| Power-iteration stopping rule (`TOL`) and cap per component (`MAX_ITER`) | 1e-12 and 50000 (the cap is never reached) |
| Seed of the power-iteration start vectors (`POWER_SEED`) | 0 |
| False-alarm levels alpha (`ALPHAS`) | 0.01 and 0.05 |
| Values of k in the sensitivity study (`K_LIST`) | 2, 5, 10, 20, 30, 50, 75, 100 (and 43) |
| Library comparisons pass below (`LIB_TOL`) | 1e-8 |
| Simulation A (`SIM_A`, `SIM_A_FRESH`, `SIM_A_ATTACKS`) | d = 5, n = 5000, seed 0; 20000 fresh points (seed 3); 50 attacks shifted by +4 (seed 1) |
| Heavy-tailed stress test (`SIM_T`) | multivariate t with 3 degrees of freedom, seed 2 |
| Sweeps over n (`SWEEP_NS`, `SWEEP_A`, `SWEEP_B`) | n = 50, 158, 500, 1581, 5000; 200 repetitions with seeds 1000 + r (A), 40 with seeds 2000 + r (B) |
| Question thresholds (`REF_FAR`, `SCREEN_SENS`) | 95% training quantile (Q3); 90% validation sensitivity (Q4) |

## Building the reports

Every simulation and real-data number in the reports is read from `docs/generated/*.tex`, which the scripts write. The exact fractions of the worked example are copied from the printed output of `src/small_example.py`, which checks them.

- **Final report.** It is written in the course's technical report template (pdfLaTeX and BibTeX), with its references in `docs/references.bib`; its Overleaf project is linked above. Build it with `latexmk -pdf final_report.tex` in `docs/`. Without latexmk, run `pdflatex final_report`, `bibtex final_report`, then `pdflatex final_report` twice.
- **Iteration reports.** We typed them in LaTeX in Overleaf, one Overleaf project each (links above). Each Overleaf project holds the report's `.tex` file in one folder with `common/`, `generated/` and `figures/`, and sets `\newcommand{\figdir}{figures/}` above `\input{common/preamble}`. To build them from this repository, run `pdflatex iteration2_report.tex` and `pdflatex iteration3_report.tex` in `docs/`, each twice so that the references resolve.

## Team and roles

| Member | Role | Main work |
|---|---|---|
| Achintya Shah | Code and repository lead | the multivariate normal functions (maximum likelihood, Cholesky, Gauss-Jordan, Mahalanobis); the simulation test and stress tests; the real-data run and the library comparison; loading the data; the repository and the README |
| Tanay Mihani | Mathematics lead; project leader in Iteration 2 | notation and definitions; derivations D1, D4 and D8; PCA from scratch (power iteration with deflation); the assumption checks on the real X-rays; the Excel plan; the demo and the numbers for the five report questions |
| Prathmesh Pise | Report and presentation lead; project leader in Iteration 3 | the assumptions; both simulations of Iteration 2; the worked example; the evaluation functions; the verification table; the final report and the slides; the final push to GitHub |

Each of us owned 27 hours of planned work (14 in Iteration 2 and 13 in Iteration 3), and every item had a second member as checker. Our Iteration 2 and 3 reports, kept here as we submitted them, list Prathmesh as "Pratham Pise". `docs/project_plan.xlsx` lists every item with its owner, checker and hours, and Section 8 of the final report describes who did what, including the final phase.

## Files

- `src/config.py`: every parameter of the study, in one place.
- `src/methods.py`: one `my_*` function per algorithm step. The docstring of each function gives its inputs, outputs and shapes, and the equation it computes, with its number in the final report.
- `src/load_data.py`: downloads, checks and describes the data.
- `src/simulate.py`: `simulate_normal` and `simulate_images` take the sample size and the seed, and return the data together with the true parameters. `simulate_attacks` and `simulate_t` draw extra data (attacks, heavy-tailed data) from given parameters.
- `src/utils.py`: the course `report()` helper, which prints every comparison in the same format, the writer for the report numbers, and Hotelling's prediction of the false-alarm rate.
- `src/small_example.py`, `src/check_simulation.py`, `src/run_real.py`, `src/report_questions.py`: the four scripts that produce the results (see the table above).
- `src/demo.py`: the presentation demo; it uses the same `my_*` functions as the scripts.
- `docs/common/`: the LaTeX preamble and the reference list shared by the iteration reports, and `defaults_extra.tex`, the placeholders all reports use.
- `docs/generated/`: the numbers, tables and printed outputs written by the scripts. The one file there that we wrote by hand is `real_defaults.tex`: it holds the placeholders the reports show until `load_data.py` and `run_real.py` have run.
