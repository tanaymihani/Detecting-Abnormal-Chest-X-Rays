"""
Iteration 2 - load PneumoniaMNIST and describe it.

The dataset is the 28x28 version of PneumoniaMNIST (MedMNIST v2), one .npz file with
keys train_images, train_labels, val_images, val_labels, test_images, test_labels.
Labels: 0 = normal, 1 = pneumonia.  It is NOT committed to Git (see README).

Run:  python src/load_data.py            (downloads to data/ if the file is missing)
Writes docs/generated/real_data.tex (numbers for the report) and two figures.
"""

import os
import sys
import urllib.request
import numpy as np

from utils import ROOT, FIG, Macros

DATA_PATH = os.path.join(ROOT, "data", "pneumoniamnist.npz")
# MedMNIST v2 on Zenodo (the 28 x 28 file is the same in both records)
URLS = [
    "https://zenodo.org/records/10519652/files/pneumoniamnist.npz?download=1",
    "https://zenodo.org/record/6496656/files/pneumoniamnist.npz?download=1",
]
SPLITS = ("train", "val", "test")


def download(path=DATA_PATH):
    """Download pneumoniamnist.npz from Zenodo to `path` (the MedMNIST+ v3.0 record first, an older
    record as a fallback) and check that it loads.  Output: the path.  Stops with instructions for a
    manual download if every URL fails."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    for url in URLS:
        try:
            print(f"downloading {url} ...")
            urllib.request.urlretrieve(url, path)
            np.load(path)["train_images"]  # sanity check
            print(f"saved to {os.path.relpath(path, ROOT)}")
            return path
        except Exception as e:  # try the next URL
            print(f"   failed: {e}")
    sys.exit(
        "Could not download PneumoniaMNIST. Download pneumoniamnist.npz by hand from\n"
        "  " + URLS[0] + "\nand save it as data/pneumoniamnist.npz."
    )


def load_pneumoniamnist(path=DATA_PATH):
    """Returns {split: (images uint8 (n,28,28), labels int (n,))}."""
    if not os.path.exists(path):
        download(path)
    f = np.load(path)
    return {s: (f[f"{s}_images"], f[f"{s}_labels"].ravel().astype(int)) for s in SPLITS}


def describe(data, macros=True):
    """Print the size, labels, missing values, duplicates and pixel statistics of every split, draw
    figures/real_samples.pdf and figures/real_mean_hist.pdf, and (if macros) write
    docs/generated/real_data.tex.  Input: data, the dict returned by load_pneumoniamnist."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    M = Macros("real_data.tex")
    print("PneumoniaMNIST (28 x 28)")
    tot = 0
    for s in SPLITS:
        img, lab = data[s]
        n0, n1 = int(np.sum(lab == 0)), int(np.sum(lab == 1))
        tot += len(lab)
        print(
            f"  {s:5s}: images {img.shape} {img.dtype}, labels {lab.shape}; "
            f"normal = {n0}, pneumonia = {n1}, pixel range [{img.min()}, {img.max()}]"
        )
        M[f"real{s.capitalize()}N"] = str(len(lab))
        M[f"real{s.capitalize()}Normal"] = str(n0)
        M[f"real{s.capitalize()}Pneu"] = str(n1)
    M["realTotalN"] = str(tot)
    M["realNcols"] = str(int(np.prod(data["train"][0].shape[1:])) + 1)  # pixels + the label

    Xall = np.concatenate([data[s][0] for s in SPLITS]).reshape(tot, -1).astype(float) / 255
    yall = np.concatenate([data[s][1] for s in SPLITS])
    n_nan = int(np.isnan(Xall).sum())
    print(f"  missing values: {n_nan};  label values: {np.unique(yall)}")
    M["realMissing"] = str(n_nan)
    # exact duplicate images inside the training normals and across splits
    tr_img, tr_lab = data["train"]
    keys = {s: [im.tobytes() for im in data[s][0]] for s in SPLITS}
    trn = [k for k, l in zip(keys["train"], tr_lab) if l == 0]
    M["realDupTrainNormal"] = str(len(trn) - len(set(trn)))
    M["realNtrain"] = str(len(set(trn)))  # training normals after removing exact duplicates
    shared = set(keys["train"]) & (set(keys["val"]) | set(keys["test"]))
    cross = len(shared)
    M["realDupCross"] = str(cross)
    # where do the shared images sit, and what are their labels? (leakage check, assumption A1)
    in_val = [l for kk, l in zip(keys["val"], data["val"][1]) if kk in shared]
    in_test = [l for kk, l in zip(keys["test"], data["test"][1]) if kk in shared]
    M["realDupCrossVal"], M["realDupCrossTest"] = str(len(in_val)), str(len(in_test))
    M["realDupCrossNormal"] = str(sum(1 for l in in_val + in_test if l == 0))
    print(
        f"  duplicate train-normal images: {len(trn) - len(set(trn))};"
        f" train images also in val/test: {cross} ({len(in_val)} in val, {len(in_test)} in test,"
        f" {sum(1 for l in in_val + in_test if l == 0)} of them normal)"
    )
    for c, name in ((0, "Normal"), (1, "Pneu")):
        M[f"realPixMean{name}"] = f"{Xall[yall == c].mean():.3f}"
        M[f"realPixStd{name}"] = f"{Xall[yall == c].std():.3f}"
    if macros:
        M.save()

    # print quality: 300 dpi for the image panels, TrueType fonts, sharp pixels
    plt.rcParams.update(
        {
            "font.size": 8,
            "figure.dpi": 150,
            "savefig.dpi": 300,
            "pdf.fonttype": 42,
            "image.interpolation": "nearest",
        }
    )
    # sample grid
    fig, ax = plt.subplots(2, 6, figsize=(7.2, 2.7))
    rng = np.random.default_rng(0)
    for r, c in enumerate((0, 1)):
        idx = rng.choice(np.nonzero(tr_lab == c)[0], 6, replace=False)
        for j, i in enumerate(idx):
            ax[r, j].imshow(tr_img[i], cmap="gray", vmin=0, vmax=255)
            ax[r, j].axis("off")
        ax[r, 0].set_title(["normal", "pneumonia"][c], loc="left", fontsize=8)
    fig.tight_layout()
    fig.savefig(f"{FIG}/real_samples.pdf")
    plt.close(fig)
    # mean images + pixel histogram
    fig, ax = plt.subplots(1, 4, figsize=(7.2, 2.0), gridspec_kw={"width_ratios": [1, 1, 1, 1.6]})
    m0 = Xall[yall == 0].mean(0).reshape(28, 28)
    m1 = Xall[yall == 1].mean(0).reshape(28, 28)
    for a, im, t in ((ax[0], m0, "mean normal"), (ax[1], m1, "mean pneumonia")):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.set_title(t)
        a.axis("off")
    lim = np.abs(m1 - m0).max()
    im2 = ax[2].imshow(m1 - m0, cmap="RdBu_r", vmin=-lim, vmax=lim)
    ax[2].set_title("pneumonia - normal")
    ax[2].axis("off")
    cb = fig.colorbar(im2, ax=ax[2], fraction=0.046, pad=0.04)
    cb.ax.tick_params(labelsize=6)
    for c, col in ((0, "#3182bd"), (1, "#d62728")):
        ax[3].hist(
            Xall[yall == c].ravel(),
            bins=50,
            density=True,
            histtype="step",
            color=col,
            label=["normal", "pneumonia"][c],
        )
    ax[3].set_xlabel("pixel value")
    ax[3].set_ylabel("density")
    ax[3].legend(frameon=False, loc="upper left", fontsize=6)
    ax[3].set_title("pixel histogram")
    fig.tight_layout()
    fig.savefig(f"{FIG}/real_mean_hist.pdf")
    plt.close(fig)
    print("  figures: figures/real_samples.pdf, figures/real_mean_hist.pdf")


if __name__ == "__main__":
    describe(load_pneumoniamnist())
