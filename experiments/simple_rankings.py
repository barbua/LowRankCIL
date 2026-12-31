"""Simpler rankings of the features (Table V), the low-rank model as the classifier with and without the constant lambda
(Section VII-C), and the overlap of the selected subsets.

  python experiments/simple_rankings.py --features features/cifar100_dinov3 --out results/selection/simple_cifar100.csv

Same classifier, constants and held-out images as experiments/feature_selection.py. Rankings for each class: PPCA, variance of
the feature within the class, random. "shared PPCA": one subset for all classes, by the mean PPCA rank over the classes.
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import load_train_test
from lowrank_cil.models import ClassStatistics
from lowrank_cil.ranking import CONSTANTS, rank_features, selected_accuracy, snr_ppca


def shared(ranking):
    return ranking.argsort(1).float().mean(0).argsort().expand(len(ranking), -1)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", required=True, help='folder with Train and Test, or "TRAIN;TEST"')
    a.add_argument("--out", required=True)
    a.add_argument("--sizes", type=int, nargs="+", default=[200, 400])
    a.add_argument("--random", type=int, default=3, help="number of random rankings")
    a = a.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    X, y, Xt, yt, names = load_train_test(a.features)
    classes, dev = len(names), X.device
    held = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[:len(y) // 10].to(dev)
    part = y.clone()
    part[held] = -1
    Xv, yv = X[held], y[held]
    out = csv.writer(open(a.out, "w", newline="", buffering=1))
    out.writerow(["quantity", "method", "k", "constant", "validation", "test"])

    full, fit = {}, {}
    for name, f in (("PPCA", snr_ppca), ("variance", lambda Z: Z.var(0))):
        full[name], fit[name] = rank_features(X, y, classes, f), rank_features(X, part, classes, f)
    full["shared PPCA"], fit["shared PPCA"] = shared(full["PPCA"]), shared(fit["PPCA"])
    for s in range(a.random):
        g = torch.Generator(dev).manual_seed(s)
        full[f"random {s}"] = fit[f"random {s}"] = torch.stack([torch.randperm(X.shape[1], generator=g, device=dev) for _ in range(classes)])
    for k in a.sizes:
        o = [len(set(p[:k].tolist()) & set(v[:k].tolist())) / k for p, v in zip(full["PPCA"], full["variance"])]
        out.writerow(["overlap of PPCA and variance, mean over the classes", "", k, "", "", round(sum(o) / len(o), 4)])
    for name in full:
        v = selected_accuracy(X, part, classes, Xv, yv, fit[name], a.sizes)
        t = selected_accuracy(X, y, classes, Xt, yt, full[name], a.sizes)
        for k in a.sizes:
            j = max(range(len(CONSTANTS)), key=v[k].__getitem__)
            out.writerow(["accuracy", name, k, CONSTANTS[j], round(v[k][j], 2), round(t[k][j], 2)])
            print(name, k, "features:", round(t[k][j], 2), flush=True)

    grid = [0.0] + CONSTANTS

    def low_rank(labels, Q, target):                                             # PPCA r = 20, all features
        S = ClassStatistics(X, labels, classes, vectors=20, covariance=False)
        n, correct = float(S.n.mean()), 0
        lams = [c * n / (n - 1) for c in grid]                                   # the constants are for covariances with 1/n
        for q, t in zip(Q.split(5000), target.split(5000)):
            correct = correct + (S.low_rank_scores(q, 20, lams).argmax(2) == t).double().sum(1)
        return (100 * correct / len(target)).tolist()
    v, t = low_rank(part, Xv, yv), low_rank(y, Xt, yt)
    j = max(range(len(grid)), key=v.__getitem__)
    for i in (j, 0):
        out.writerow(["low-rank classifier", "PPCA r=20", X.shape[1], grid[i], round(v[i], 2), round(t[i], 2)])
        print("low-rank classifier, constant", grid[i], round(t[i], 2), flush=True)


if __name__ == "__main__":
    main()
