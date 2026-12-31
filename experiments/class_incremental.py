"""Class-incremental learning on saved features: all classifiers of the paper, both protocols.

Tables I, II, III and VI of the paper, and Table S3 of the supplement.

  python experiments/class_incremental.py --features features/cifar100_dinov3 --orders 20 --lfa --select \\
         --out results/fixed/cifar100_dinov3.csv
  python experiments/class_incremental.py --features features/cifar100_dinov3 --orders 20 --constants held-out \\
         --out results/held_out/cifar100_dinov3.csv
  python experiments/class_incremental.py --adapted features/adapted --out results/fixed/cifar100_vitb16_adapted.csv

--constants fixed      the constants chosen on CIFAR-10 (experiments/choose_constants_cifar10.py); nothing is tuned here
--constants held-out   for comparison: the value with the highest accuracy on 10% of the images of the first task
Order -1 in the output is the class order of the published results.
"""
import argparse
import csv
import glob
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import held_out_mask, load_train_test
from lowrank_cil.models import ClassStatistics, fecam_scores, lfa_scores, nearest_mean_scores
from lowrank_cil.protocols import accuracy, all_plans, equal_tasks, half_base

# chosen on CIFAR-10, in units of the mean variance (see lowrank_cil/models.py)
FIXED = {"distance": 10.0, "likelihood": 0.3, "FeCAM": 10.0, "shared covariance": 0.3, "ridge": 0.3}
SELECTION = {("separate", 100): 1.0}                                            # PPCA on selected features: 3, except this
GRID = {"distance": [0.0, 0.03, 0.1, 0.3, 1, 3, 10, 30, 100], "FeCAM": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
        "shared covariance": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0],
        "ridge": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]}
RANKS = (0, 1, 2, 5, 10, 20, 50, 100, "full")


class Results:
    def __init__(self, path):
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        self.file = open(path, "w", newline="", buffering=1)
        self.csv = csv.writer(self.file)
        self.csv.writerow(["classifier", "protocol", "steps", "order", "average", "final", "constant"])
        self.all = {}

    def add(self, name, plan, a, constant=""):
        """a: accuracies after each task"""
        self.csv.writerow([name, plan.protocol, plan.steps, plan.order, round(sum(a) / len(a), 4), round(a[-1], 4), constant])
        self.all.setdefault((name, plan.protocol, plan.steps, plan.order < 0), []).append((sum(a) / len(a), a[-1]))

    def show(self):
        for (name, protocol, steps, published), v in self.all.items():
            m = [sum(x[i] for x in v) / len(v) for i in (0, 1)]
            print(f"{name:28s} {protocol:9s} {steps:2d}{' published order' if published else ''}: average {m[0]:.2f}, final {m[1]:.2f} ({len(v)} orders)")


def evaluate_linear(stats, Xt, yt, plans, constant, results):
    """Shared covariance and ridge regression, refitted after every task. constant(kind, plan) -> value"""
    done = {}
    for kind in ("shared covariance", "ridge"):
        for p in plans:
            k, a, scatter, have = constant(kind, p), [], 0, 0
            for seen in p.seen:
                scatter, have = scatter + stats.scatter(seen[have:].tolist()), len(seen)
                key = (kind, k, tuple(sorted(seen.tolist())))
                if key not in done:
                    W, b = stats.linear_weights(kind, seen, scatter, k)
                    s = torch.isin(yt, seen)
                    done[key] = 100 * float((seen[(Xt[s] @ W + b).argmax(1)] == yt[s]).double().mean())
                a.append(done[key])
            results.add(kind, p, a, k)


def evaluate_fixed(X, y, Xt, yt, plans, results, ranks=RANKS, likelihood=True, with_lfa=False, select=False):
    classes = int(y.max()) + 1
    stats = ClassStatistics(X, y, classes)
    unit = [float(stats.values[p.first].mean()) for p in plans]                  # mean variance over the first task
    units = sorted(set(unit))
    where = [units.index(u) for u in unit]

    def record(name, scores, constant=""):
        for p, j in zip(plans, where):
            T = (scores if scores.dim() == 2 else scores[j]).to(yt.device)
            results.add(name, p, [accuracy(T, yt, seen) for seen in p.seen], constant)

    record("nearest class mean", nearest_mean_scores(stats.mean, Xt))
    for r in ranks:
        name = "full covariance" if r == "full" else f"PPCA r={r}"
        record(name, stats.low_rank_scores(Xt, r, [FIXED["distance"] * u for u in units]), FIXED["distance"])
        if likelihood:
            record(name + ", likelihood", stats.low_rank_scores(Xt, r, [FIXED["likelihood"] * u for u in units], True), FIXED["likelihood"])
    record("FeCAM", fecam_scores(X, y, classes, Xt, [FIXED["FeCAM"]])[0], FIXED["FeCAM"])
    evaluate_linear(stats, Xt, yt, plans, lambda kind, p: FIXED[kind], results)
    if with_lfa:
        for name, k in (("LFA r=20", "distance"), ("LFA r=20, likelihood", "likelihood")):
            record(name, lfa_scores(X, y, classes, Xt, [FIXED[k] * u for u in units], logdet=k == "likelihood"), FIXED[k])
    if select:
        evaluate_selection(X, y, Xt, yt, plans, unit, stats, results)


def evaluate_selection(X, y, Xt, yt, plans, unit, stats, results, rank=20):
    """PPCA on m features, selected for each class, or once on the first task and shared by all classes."""
    classes = len(stats.mean)
    ranking = torch.stack([((stats.values[c][:rank] - stats.values[c][rank:].mean()) * stats.vectors[c][:, :rank].double() ** 2)
                          .sum(1).argsort(descending=True) for c in range(classes)])       # by the signal-to-noise ratio
    place = ranking.argsort(1).double()

    def scores(subsets, lam):
        out = torch.empty(len(Xt), classes, device=X.device)
        for c, i in enumerate(subsets):
            Z = X[y == c][:, i]
            l, V = torch.linalg.eigh(torch.cov(Z.T.double()))
            l, V = l.flip(0).clamp_min(0), V.flip(1)[:, :rank].float()
            D = Xt[:, i] - Z.mean(0)
            P = (D @ V) ** 2
            out[:, c] = -(P @ (1 / (l[:rank] + lam)).float() + ((D ** 2).sum(1) - P.sum(1)).clamp_min(0) / float(l[rank:].mean() + lam))
        return out

    for m in (100, 200, 400):
        last = None
        for p, u in zip(plans, unit):
            if (p.order, len(p.first)) != last:                                  # plans with the same first task are neighbors
                last = (p.order, len(p.first))
                shared = place[p.first].mean(0).argsort()[:m]
                tables = {"separate": scores(ranking[:, :m], SELECTION.get(("separate", m), 3.0) * u),
                          "shared": scores([shared] * classes, SELECTION.get(("shared", m), 3.0) * u)}
            for name, T in tables.items():
                results.add(f"PPCA r=20, {m} features, {name}", p, [accuracy(T, yt, seen) for seen in p.seen], SELECTION.get((name, m), 3.0))


def evaluate_held_out(X, y, Xt, yt, plans, results, limit=40000):
    """The constants are chosen on held-out images of the first task; the models are then fitted to all images."""
    classes, held = int(y.max()) + 1, held_out_mask(len(y), X.device)
    q = torch.randperm(len(y), generator=torch.Generator().manual_seed(0)).to(X.device)[:len(y) // 10]
    Xv, yv = X[q], y[q]
    unit = float(torch.stack([X[y == c].var(0).mean() for c in range(classes)]).mean())
    first = {(p.order, len(p.first)): p.first for p in plans}
    choice = {}

    def best(accuracies):
        return max(range(len(accuracies)), key=accuracies.__getitem__)                      # the smallest constant if tied

    def choose(name, table, grid):                                                         # table: [constant, image, class]
        for key, f in first.items():
            s = torch.isin(yv[:table.shape[1]], f).to(table.device)
            g = f.to(table.device)
            lab = yv[:table.shape[1]].to(table.device)[s]
            choice[name, key] = best([float((g[T[s][:, g].argmax(1)] == lab).double().mean()) for T in table])

    part = ClassStatistics(X, y, classes, ~held)
    for r in (20, 100):
        choose(f"PPCA r={r}", part.low_rank_scores(Xv[:limit], r, [unit * c for c in GRID["distance"]]), GRID["distance"])
    choose("FeCAM", fecam_scores(X, y, classes, Xv[:limit], GRID["FeCAM"], ~held), GRID["FeCAM"])
    for kind in ("shared covariance", "ridge"):
        for key, f in first.items():
            s, scatter, a = torch.isin(yv, f), part.scatter(f.tolist()), []
            for k in GRID[kind]:
                W, b = part.linear_weights(kind, f, scatter, k)
                a.append(float((f[(Xv[s] @ W + b).argmax(1)] == yv[s]).double().mean()))
            choice[kind, key] = best(a)
    del part

    full = ClassStatistics(X, y, classes)

    def record(name, grid, compute):
        used = sorted({j for (n, _), j in choice.items() if n == name})
        for j in used:                                                                     # one constant at a time
            T = compute(grid[j]).to(yt.device)
            for p in plans:
                if choice[name, (p.order, len(p.first))] == j:
                    results.add(name, p, [accuracy(T, yt, seen) for seen in p.seen], grid[j])
    for r in (20, 100):
        record(f"PPCA r={r}", GRID["distance"], lambda c: full.low_rank_scores(Xt, r, [unit * c])[0])
    record("FeCAM", GRID["FeCAM"], lambda c: fecam_scores(X, y, classes, Xt, [c])[0])
    evaluate_linear(full, Xt, yt, plans, lambda kind, p: GRID[kind][choice[kind, (p.order, len(p.first))]], results)


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--features", help='folder with Train and Test, or "TRAIN;TEST"')
    a.add_argument("--adapted", help="folder written by experiments/adapt_first_task.py")
    a.add_argument("--out", required=True)
    a.add_argument("--orders", type=int, default=20, help="number of random class orders")
    a.add_argument("--constants", choices=["fixed", "held-out"], default="fixed")
    a.add_argument("--lfa", action="store_true", help="also the diagonal-noise model")
    a.add_argument("--select", action="store_true", help="also PPCA on selected features")
    a = a.parse_args()
    if bool(a.features) == bool(a.adapted):
        raise SystemExit("give either --features or --adapted")
    t, results = time.time(), Results(a.out)
    if a.adapted:                                                                # one network, and one file, per class order
        for f in sorted(glob.glob(os.path.join(a.adapted, "*.pt"))):
            Z = torch.load(f, map_location="cuda", weights_only=True)
            protocol, number = os.path.basename(f)[:-3].split("_order")
            plans = half_base(Z["order"], int(number), (10,)) if protocol == "half" else equal_tasks(Z["order"], int(number), (int(protocol[2:]),))
            data = Z["train"].float(), Z["y"], Z["test"].float(), Z["yt"]
            if a.constants == "fixed":
                evaluate_fixed(*data, plans, results, ranks=(20, 100, "full"), likelihood=False)
            else:
                evaluate_held_out(*data, plans, results)
            print(f"{os.path.basename(f)}: {time.time() - t:.0f} s", flush=True)
    else:
        X, y, Xt, yt, names = load_train_test(a.features)
        plans = all_plans(len(names), a.orders)
        if a.constants == "fixed":
            evaluate_fixed(X, y, Xt, yt, plans, results, with_lfa=a.lfa, select=a.select)
        else:
            evaluate_held_out(X, y, Xt, yt, plans, results)
    results.show()
    print(f"finished in {time.time() - t:.0f} s")


if __name__ == "__main__":
    main()
