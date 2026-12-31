"""One subset of features for all classes, chosen by the SNR on the first task or at random (Section VII-D, last paragraph).

  python experiments/random_subset.py --features features/cifar100_dinov3 --out results/selection/random_subset_cifar100.csv

Half-base protocol, 20 class orders, full covariance rule; the constant is chosen on held-out images of the first task.
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import load_train_test
from lowrank_cil.protocols import accuracy, class_order, half_base
from lowrank_cil.ranking import CONSTANTS, rank_features, snr_ppca


def scores(X, y, classes, Q, subset):
    out = torch.empty(len(CONSTANTS), len(Q), classes, device=X.device)
    for c in range(classes):
        Z = X[y == c][:, subset]
        l, V = torch.linalg.eigh(torch.cov(Z.T.double()))
        w = torch.stack([1 / (l.clamp_min(0) + r) for r in CONSTANTS], 1).float()
        out[:, :, c] = -(((Q[:, subset] - Z.mean(0)) @ V.float()) ** 2 @ w).T
    return out


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", required=True)
    a.add_argument("--out", required=True)
    a.add_argument("--sizes", type=int, nargs="+", default=[200])
    a.add_argument("--orders", type=int, default=20)
    a = a.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    X, y, Xt, yt, names = load_train_test(a.features)
    classes, dev = len(names), X.device
    held = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))[:len(y) // 10].to(dev)
    part = y.clone()
    part[held] = -1
    place, place_part = [rank_features(X, t, classes, snr_ppca).argsort(1).float() for t in (y, part)]
    out = csv.writer(open(a.out, "w", newline="", buffering=1))
    out.writerow(["subset", "k", "order", "average", "final"])
    finals = {}
    for s in range(a.orders):
        plan = half_base(class_order(classes, s, dev), s, (10,))[0]
        random = torch.randperm(X.shape[1], generator=torch.Generator().manual_seed(1000 + s)).to(dev)
        for k in a.sizes:
            subsets = {"SNR, first task": (place_part[plan.first].mean(0).argsort()[:k], place[plan.first].mean(0).argsort()[:k]),
                       "random": (random[:k], random[:k])}
            for name, (fit, full) in subsets.items():
                v = [accuracy(T, y[held], plan.first) for T in scores(X, part, classes, X[held], fit)]
                T = scores(X, y, classes, Xt, full)[max(range(len(v)), key=v.__getitem__)]
                r = [accuracy(T, yt, seen) for seen in plan.seen]
                out.writerow([name, k, s, round(sum(r) / len(r), 3), round(r[-1], 3)])
                finals.setdefault((name, k), []).append(r[-1])
    for (name, k), v in finals.items():
        print(f"{name}, {k} features: final accuracy {sum(v) / len(v):.2f} ({len(v)} orders)")


if __name__ == "__main__":
    main()
