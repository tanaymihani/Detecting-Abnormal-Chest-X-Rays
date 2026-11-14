# data/

`src/load_data.py` downloads `pneumoniamnist.npz` (PneumoniaMNIST from MedMNIST v2, 28 x 28) into this folder the first time it runs. The file is not in Git; `.gitignore` excludes `data/*.npz`.

If the download fails, get `pneumoniamnist.npz` from https://zenodo.org/records/10519652 and put it here.
