"""Simulations of the supplement (Section S4): recovery of the relevant features and errors of the estimates.

  python experiments/simulations.py all --out results/simulations

table       Table S1 and Figure S2: 500 data sets for each n and each number of irrelevant features
iterations  Figure S1: errors after every iteration, for one data set
rate        Figure S3: error of the PPCA signal variances for data from the PPCA model
"""
import argparse
import csv
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil import simulation as S


def errors(a, p, signal, psi):
    """Mean absolute errors of the signal variances, noise variances and SNRs of every data set"""
    return torch.stack([(a - signal).abs().mean(1), (p - psi).abs().mean(1), (a / p - signal / psi).abs().mean(1)], 1)


def table(path, runs=500):
    out = csv.writer(open(os.path.join(path, "errors.csv"), "w", newline="", buffering=1))
    out.writerow(["irrelevant features", "n", "method", "runs"] + [a + b for a in ("recovery %", "err signal", "err noise", "err SNR") for b in ("", " se")])
    for irrelevant in (100, 50, 10):
        for n in (50, 100, 300, 500, 1000):
            R = {}
            for b in range(runs // 50):
                X, signal, psi = S.make_data(50, n, irrelevant, seed=7000000 * irrelevant + 100 * n + b)
                for m, (a, p) in S.estimate(X).items():
                    hits = 10.0 * ((a / p).topk(10, 1).indices < 10).sum(1)
                    R.setdefault(m, []).append(torch.cat([hits[:, None], errors(a, p, signal, psi)], 1))
            for m, v in R.items():
                v = torch.cat(v)
                out.writerow([irrelevant, n, m, len(v)] + [round(float(x), 4) for q in zip(v.mean(0), v.std(0) / len(v) ** 0.5) for x in q])
            print(irrelevant, n, "recovered:", "  ".join(f"{m} {float(torch.cat(v)[:, 0].mean()):.1f}%" for m, v in R.items()), flush=True)


def iterations(path, n=1000, irrelevant=100, steps=200, seed=0):
    X, signal, psi = S.make_data(1, n, irrelevant, seed)
    variance = X.var(1)
    Y, snr = X / variance.sqrt()[:, None], {}
    out = csv.writer(open(os.path.join(path, "iterations.csv"), "w", newline=""))
    out.writerow(["method", "iteration", "err signal", "err noise", "err SNR"])
    for m, f in S.ESTIMATORS.items():
        trace = []

        def keep(a, p):
            trace.append(errors(a * variance, p * variance, signal, psi)[0].tolist())
        a, p = f(Y) if m == "PPCA" else f(Y, iterations=steps, trace=keep)
        if m == "PPCA":
            keep(a, p)
            trace *= steps
        snr[m] = (a / p)[0]
        for j, e in enumerate(trace):
            out.writerow([m, j + 1] + [round(x, 5) for x in e])
        print(m, "errors after the last iteration (signal, noise, SNR):", [round(x, 3) for x in trace[-1]])
    out = csv.writer(open(os.path.join(path, "iterations_snr.csv"), "w", newline=""))
    out.writerow(["feature", "true"] + list(snr))
    for j in range(10 + irrelevant):
        out.writerow([j + 1, round(float((signal / psi)[0, j]), 4)] + [round(float(snr[m][j]), 4) for m in snr])


def rate(path, runs=50, irrelevant=100, noise=3.0):
    out = csv.writer(open(os.path.join(path, "ppca_rate.csv"), "w", newline=""))
    out.writerow(["n", "err signal", "err signal se"])
    for k in range(11):
        n, e = 100 * 2 ** k, []
        for s in range(runs):                                                    # one at a time: up to 102,400 observations
            X, signal, _ = S.make_data(1, n, irrelevant, seed=1000 * k + s, noise=noise)
            e.append((S.ppca(X)[0] - signal).abs().mean())
        e = torch.stack(e)
        out.writerow([n, round(float(e.mean()), 5), round(float(e.std() / runs ** 0.5), 5)])
        print(f"n = {n}: error {float(e.mean()):.4f}", flush=True)


if __name__ == "__main__":
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("part", choices=["all", "table", "iterations", "rate"])
    a.add_argument("--out", default="results/simulations")
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    for name, f in (("iterations", iterations), ("rate", rate), ("table", table)):
        if a.part in ("all", name):
            f(a.out)
