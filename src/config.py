"""
Every parameter of the study, in one place. The scripts import them from here; the README and Table 3 of
the final report list them with how they were chosen. Change a value here and re-run the scripts to see
its effect (src/demo.py also takes --alpha and --k on the command line).
"""

# ---- the method (src/run_real.py and src/report_questions.py) -------------------------------
TARGET = 0.90  # explained-variance rule for k, final report eq. (3); gives k = 43
KMAX = 100  # eigenpairs computed by power iteration
TOL = 1e-12  # power-iteration stopping rule ||w_new - w|| < TOL
MAX_ITER = 50000  # power-iteration cap per component (never reached)
POWER_SEED = 0  # seed of the random start vectors of power iteration
ALPHAS = (0.01, 0.05)  # false-alarm levels alpha of the chi-squared threshold, eq. (7)
K_LIST = (2, 5, 10, 20, 30, 50, 75, 100)  # values of k in the sensitivity study (plus the 90% k)
LIB_TOL = 1e-8  # a comparison with a library passes below this (rounding level)

# ---- the five assigned report questions (src/report_questions.py) ----------------------------
REF_FAR = 0.05  # Q3: each score's threshold flags this share of the training normals
SCREEN_SENS = 0.90  # Q4: a screening threshold catches this share of validation pneumonia

# ---- the simulations (src/check_simulation.py) ------------------------------------------------
SIM_A = dict(d=5, n=5000, seed=0)  # Simulation A: N(0, Sigma), Sigma = B B^T + 5 I
SIM_A_FRESH = dict(size=20000, seed=3)  # fresh normal points for the out-of-sample check
SIM_A_ATTACKS = dict(m=50, shift=4.0, seed=1)  # abnormal points: the mean shifted by +4
SIM_T = dict(df=3, seed=2)  # heavy-tailed stress test (multivariate t)
SWEEP_NS = (50, 158, 500, 1581, 5000)  # sample sizes of the error-against-n sweeps
SWEEP_A = dict(reps=200, seed0=1000)  # Simulation A sweep: 200 repetitions, seeds 1000 + r
SWEEP_B = dict(reps=40, seed0=2000)  # Simulation B sweep: 40 repetitions, seeds 2000 + r
