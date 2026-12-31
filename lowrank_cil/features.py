"""Saved features: one .mat file per class with the variables `feature` (images x dimensions) and `index`."""
import os
import re

import numpy as np
import torch
from scipy.io import loadmat, savemat


def load_features(folder, names=None, device="cuda"):
    """Return (features, labels, file names). Classes are numbered in the alphabetical order of the files.

    Pass the names of the training folder when loading the test folder, so that the labels agree."""
    names = names or sorted(f for f in os.listdir(folder) if f.endswith(".mat"))
    if not names:
        raise SystemExit(f"no .mat files in {folder}")
    parts = [torch.from_numpy(loadmat(os.path.join(folder, f))["feature"].astype("float32")) for f in names]
    y = torch.cat([torch.full((len(p),), c) for c, p in enumerate(parts)]).to(device)
    X = torch.empty(len(y), parts[0].shape[1], device=device)
    i = 0
    for c in range(len(parts)):                                  # class by class, to need the memory only once
        X[i:i + len(parts[c])] = parts[c].to(device)
        i += len(parts[c])
        parts[c] = None
    return X, y, names


def load_train_test(root, device="cuda"):
    """`root` holds the folders Train and Test; "TRAIN;TEST" names two separate folders."""
    train, test = root.split(";") if ";" in root else (os.path.join(root, "Train"), os.path.join(root, "Test"))
    X, y, names = load_features(train, None, device)
    Xt, yt, _ = load_features(test, names, device)
    return X, y, Xt, yt, names


def save_class(folder, number, name, feature, index):
    os.makedirs(folder, exist_ok=True)
    path = os.path.join(folder, f"{number:04d}_{re.sub(r'[^A-Za-z0-9_-]', '_', name)}.mat")
    if not np.isfinite(feature).all():
        raise SystemExit(f"the features of class {name} are not finite")
    savemat(path + ".tmp", {"feature": feature, "index": index}, appendmat=False)
    os.replace(path + ".tmp", path)                              # a file is either complete or absent


def held_out_mask(n, device="cuda"):
    """The same random 10% of the training images in all experiments that need a validation set."""
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[torch.randperm(n, generator=torch.Generator().manual_seed(0))[:n // 10].to(device)] = True
    return mask
