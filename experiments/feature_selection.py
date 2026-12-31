"""Feature selection on the standard test sets: Table IV and Figure 1 of the paper, and the fitting times.

  python experiments/feature_selection.py --features features/cifar100_dinov3 --seeds 0 1 2 --out results/selection/cifar100.csv

SNR methods  the features of each class are ranked by the SNR of a rank 20 model (PPCA, LFA, ELF, HeteroPCA); Mahalanobis
             classifier with the sample covariance matrix of the selected features + constant * I
FSA, TISP    linear softmax classifier on standardized features, one subset for all classes
The constant and the learning rate are chosen on the same 10% of the training images; no test image is used for this.
Finished rows are kept, so an interrupted run can be continued with the same command.
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil import fsa_tisp
from lowrank_cil.features import load_train_test
from lowrank_cil.ranking import CONSTANTS, SNR, rank_features, selected_accuracy

RATES = [1e-3, 3e-4, 1e-4, 3e-5, 1e-5, 3e-6]


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", required=True, help='folder with Train and Test, or "TRAIN;TEST"')
    a.add_argument("--out", required=True)
    a.add_argument("--sizes", type=int, nargs="+", default=[200, 400, 600, 800, 1000, 1024], help="numbers of features; the last one is all of them")
    a.add_argument("--seeds", type=int, nargs="+", default=[0], help="repetitions of FSA and TISP")
    a.add_argument("--methods", nargs="+", default=["FSA", "TISP", *SNR])
    a = a.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done, new = {}, not os.path.exists(a.out)
    if not new:
        done = {tuple(r[:4]): float(r[4]) for r in list(csv.reader(open(a.out)))[1:]}
    file = open(a.out, "a", newline="", buffering=1)
    out = csv.writer(file)
    if new:
        out.writerow(["part", "method", "k", "seed", "accuracy", "seconds"])

    def put(part, method, k, seed, value, seconds=0.0):
        done[part, method, str(k), str(seed)] = round(value, 2)
        out.writerow([part, method, k, seed, round(value, 2), round(seconds, 1)])
        print(part, method, k, seed, round(value, 2), f"({seconds:.1f} s)", flush=True)

    X, y, Xt, yt, names = load_train_test(a.features)
    classes, full = len(names), X.shape[1]
    q = torch.randperm(len(y), generator=torch.Generator().manual_seed(0))
    held, rest = q[:len(y) // 10], q[len(y) // 10:]
    mean, sd = X.mean(0), X.std(0)

    X.sub_(mean).div_(sd), Xt.sub_(mean).div_(sd)
    Xv, yv = X[held.to(X.device)], y[held.to(X.device)]
    for m in (m for m in a.methods if m in ("FSA", "TISP")):
        for k in a.sizes:
            def run(part, lr, seed, index, Q, labels):
                key = part, m, str(k), str(seed)
                if key not in done:
                    net, seconds = fsa_tisp.fit(X, y, m, k, lr, seed=seed, index=index)
                    put(part, m, k, seed, fsa_tisp.accuracy(net, Q, labels), seconds)
                return done[key]
            v = {}
            for j, lr in enumerate(RATES):                                       # smaller until the smallest is not the best
                v[lr] = run(f"validation lr={lr}", lr, 0, rest, Xv, yv)
                if j >= 3 and max(v, key=v.get) != lr:
                    break
            best = max(v, key=v.get)
            for s in a.seeds:
                run(f"test lr={best}", best, s, None, Xt, yt)
    X.mul_(sd).add_(mean), Xt.mul_(sd).add_(mean)

    Xv = X[held.to(X.device)]
    part = y.clone()
    part[held.to(y.device)] = -1                                                 # labels without the held-out images
    for m in (m for m in a.methods if m in SNR):
        sizes = [k for k in a.sizes if k < full or m == "PPCA"]                  # with all features the methods coincide
        for name, labels, Q, target in (("test", y, Xt, yt), ("validation", part, Xv, yv)):
            missing = [k for k in sizes if (f"{name} constant={CONSTANTS[-1]}", m, str(k), "0") not in done]
            if not missing:
                continue
            torch.cuda.synchronize()
            t = time.time()
            ranking = rank_features(X, labels, classes, SNR[m])
            torch.cuda.synchronize()
            if name == "test":
                put("fit time", m, 0, 0, 0.0, time.time() - t)
            acc = selected_accuracy(X, labels, classes, Q, target, ranking, missing)
            for k in missing:
                for c, value in zip(CONSTANTS, acc[k]):
                    put(f"{name} constant={c}", m, k, 0, value)


if __name__ == "__main__":
    main()
