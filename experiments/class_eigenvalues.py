"""Number of eigenvalues of the class covariance matrices above lambda = 10 times the mean variance (Section VII-C).

  python experiments/class_eigenvalues.py features/cifar100_dinov3/Train features/cifar100_vitb16/Train ...
"""
import os
import sys

import numpy as np
from scipy.io import loadmat

for folder in sys.argv[1:]:
    files = sorted(f for f in os.listdir(folder) if f.endswith(".mat"))
    files, spectra = files[::max(1, len(files) // 20)][:20], []
    for f in files:
        Z = loadmat(os.path.join(folder, f))["feature"].astype(float)
        s = np.linalg.svd(Z - Z.mean(0), compute_uv=False) ** 2 / (len(Z) - 1)
        spectra.append(np.pad(s, (0, max(0, Z.shape[1] - len(s))))[:Z.shape[1]])
    E = np.array(spectra)
    counts = {c: np.median((E > c * E.mean()).sum(1)) for c in (3, 10, 30)}
    print(f"{folder}: {len(files)} classes, dimension {E.shape[1]}; median number of eigenvalues above "
          + ", ".join(f"{c} x mean variance: {n:g}" for c, n in counts.items()))
