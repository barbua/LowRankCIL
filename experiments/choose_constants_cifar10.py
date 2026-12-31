"""Choice of the regularization constants on CIFAR-10 (Section S5 and Table S2 of the supplement).

  python experiments/choose_constants_cifar10.py rules --weights weights/vitb16.safetensors --data data \\
         --dinov3 features/cifar10_dinov3 --out results/constants            (about 40 minutes)
  python experiments/choose_constants_cifar10.py others --weights ... --data ... --dinov3 ... --out ...
  python experiments/choose_constants_cifar10.py summary --out results/constants

rules    compares five rules that choose the constant on held-out images of the first task with the fixed value 10. Each
         repetition: a random class order, 500 random training images for each class, a first task of 2 or 5 classes, and
         features from DINOv3, from ViT-B/16, and from ViT-B/16 adapted on the first task.
others   loss of fixed constants for the classifiers that `rules` does not cover: ridge regression with larger constants,
         the Gaussian likelihood, LFA, and PPCA on selected features. Frozen features only.
"""
import argparse
import csv
import os
import sys
import time

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import load_train_test
from lowrank_cil.models import ClassStatistics, fecam_scores, lfa_scores
from lowrank_cil.vit import AdaptedViT, adapt, cifar, extract

CLASSES, FIXED = 10, 10.0
LOW_RANK = [0.0, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0]
GRID = {"PPCA r=20": LOW_RANK, "PPCA r=100": LOW_RANK, "full covariance": LOW_RANK[1:], "FeCAM": [0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0],
        "shared covariance": [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0], "ridge": [1e-5, 3e-5, 1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 0.1]}


# ---- rules: scores of the held-out images [constant, image, class] and their labels -> index of the constant
def held_out_accuracy(S, y):
    return (S.argmax(2) == y).double().mean(1)


def highest_smallest(S, y):
    a = held_out_accuracy(S, y).tolist()
    return a.index(max(a))


def highest_largest(S, y):
    a = held_out_accuracy(S, y)
    return int(torch.nonzero(a >= a.max() - 1e-9)[-1])


def within_one_error(S, y):
    a, n = held_out_accuracy(S, y), len(y)
    p = min(float(a.max()), (n + 1) / (n + 2))                                   # so that the standard error is not 0 at 100%
    return torch.nonzero(a >= a.max() - (p * (1 - p) / n) ** 0.5)[:, 0]


def one_error_largest(S, y):
    return int(within_one_error(S, y)[-1])


def one_error_middle(S, y):
    return int(round(float(within_one_error(S, y).double().mean()) + 1e-6))


def lowest_cross_entropy(S, y):
    """Cross-entropy of softmax(b * scores); the factor b is fitted for every constant by a search on a grid."""
    out = []
    for Z in S.double():
        Z = Z - Z.gather(1, y[:, None])
        chunk = max(1, int(5e7 // Z.numel()))

        def loss(t):
            return torch.cat([torch.logsumexp(Z[None] * (10 ** u)[:, None, None], 2).mean(1) for u in t.split(chunk)])
        t, h = torch.linspace(-8, 6, 57, dtype=torch.float64, device=Z.device), 0.25
        for _ in range(3):
            center = t[int(loss(t).argmin())]
            t, h = center + torch.linspace(-h, h, 21, dtype=torch.float64, device=Z.device), h / 10
        out.append(float(loss(t).min()))
    return out.index(min(out))


RULES = {"(i) highest accuracy, smallest value": highest_smallest, "(ii) highest accuracy, largest value": highest_largest,
         "(iii) one standard error, largest value": one_error_largest, "(iv) one standard error, middle value": one_error_middle,
         "(v) lowest cross-entropy": lowest_cross_entropy}


# ---- data
def draw(repetition, labels):
    """Class order, 500 images for each class from every set of labels, and the mask of the held-out images"""
    g = torch.Generator().manual_seed(repetition)
    order, picks = torch.randperm(CLASSES, generator=g).tolist(), []
    for y in labels:
        y = y.cpu()
        picks.append(torch.cat([torch.nonzero(y == c)[:, 0][torch.randperm(int((y == c).sum()), generator=g)[:500]] for c in range(CLASSES)]).cuda())
    held = torch.zeros(500 * CLASSES, dtype=torch.bool)
    held[torch.randperm(500 * CLASSES, generator=g)[:50 * CLASSES]] = True
    return order, picks, held.cuda()


def table(kind, X, y, S, use, Q, order, constants, unit):
    """Scores [constant, image, position in `order`] of a classifier whose models do not depend on the other classes"""
    if kind == "FeCAM":
        T = 0.5 * fecam_scores(X, y, CLASSES, Q, constants, use).cuda()
    else:
        T = 0.5 * S.low_rank_scores(Q, {"PPCA r=20": 20, "PPCA r=100": 100, "full covariance": "full"}[kind], [c * unit for c in constants])
    return T[:, :, order]


def linear_table(kind, S, Q, classes, constants):
    scatter = S.scatter(classes)
    return torch.stack([Q @ W + b for W, b in (S.linear_weights(kind, torch.tensor(classes, device=Q.device), scatter, c) for c in constants)])


def curves(tables, labels, seen):
    """Average and final accuracy for every constant; tables(classes seen) -> scores"""
    a = []
    for classes in seen:
        m, t = torch.isin(labels, torch.tensor(classes, device=labels.device)), torch.tensor(classes, device=labels.device)
        a.append([100 * float((t[Z.argmax(1)] == labels[m]).double().mean()) for Z in tables(classes, m)])
    a = torch.tensor(a)
    return a.mean(0).tolist(), a[-1].tolist()


def rules(a):
    (images, y), (test, yt) = cifar("CIFAR10", a.data, True), cifar("CIFAR10", a.data, False)
    net = AdaptedViT(a.weights).cuda()
    V, Vt = extract(net, images, False), extract(net, test, False)
    del net
    DX, Dy, DXt, Dyt, _ = load_train_test(a.dinov3)
    file = open(os.path.join(a.out, "cifar10_rules.csv"), "w", newline="", buffering=1)
    out, t = csv.writer(file), time.time()
    out.writerow(["repetition", "first task", "features", "classifier", "constant", "average", "final", "chosen by"])
    for rep in range(a.repetitions):
        order, (pick, pick_dino), held = draw(rep, (y, Dy))
        for k in (2, 5):
            seen = [order[:k * (i + 1)] for i in range(CLASSES // k)]
            first = torch.tensor(seen[0], device="cuda")
            net = adapt(a.weights, images[pick], y[pick], first, ~held, 5000 + rep)
            sets = {"ViT-B/16, adapted": (extract(net, images[pick], True), y[pick], extract(net, test, True), yt),
                    "ViT-B/16": (V[pick], y[pick], Vt, yt), "DINOv3": (DX[pick_dino], Dy[pick_dino], DXt, Dyt)}
            del net
            for features, (X, lab, Xt, labt) in sets.items():
                part, full = ClassStatistics(X, lab, CLASSES, ~held), ClassStatistics(X, lab, CLASSES)
                unit, q = float(full.values[first].mean()), held & torch.isin(lab, first)
                target = torch.tensor([seen[0].index(int(c)) for c in lab[q]])
                for kind, grid in GRID.items():
                    if kind in ("shared covariance", "ridge"):
                        S = linear_table(kind, part, X[q], seen[0], grid)
                        average, final = curves(lambda cl, m: linear_table(kind, full, Xt[m], cl, grid), labt, seen)
                    else:
                        S = table(kind, X, lab, part, ~held, X[q], seen[0], grid, unit)
                        T = table(kind, X, lab, full, None, Xt, order, grid, unit)
                        average, final = curves(lambda cl, m: T[:, m][:, :, :len(cl)], labt, seen)
                    chosen = {}
                    for name, rule in RULES.items():
                        chosen.setdefault(rule(S.cpu(), target), []).append(name.split()[0])
                    for j, c in enumerate(grid):
                        out.writerow([rep, k, features, kind, c, round(average[j], 4), round(final[j], 4), " ".join(chosen.get(j, []))])
            print(f"repetition {rep}, first task of {k} classes: {time.time() - t:.0f} s", flush=True)
    file.close()
    summary(a)


def others(a):
    (images, y), (test, yt) = cifar("CIFAR10", a.data, True), cifar("CIFAR10", a.data, False)
    net = AdaptedViT(a.weights).cuda()
    V, Vt = extract(net, images, False), extract(net, test, False)
    del net
    DX, Dy, DXt, Dyt, _ = load_train_test(a.dinov3)
    grid, loss = [0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0, 100.0], {}
    for rep in range(a.repetitions):
        order, (pick, pick_dino), _ = draw(rep, (y, Dy))
        o = torch.tensor(order, device="cuda")
        for X, lab, Xt, labt in ((V[pick], y[pick], Vt, yt), (DX[pick_dino], Dy[pick_dino], DXt, Dyt)):
            S = ClassStatistics(X, lab, CLASSES)

            def add(name, T, constants=grid):                                    # T: scores with the classes in their own order
                acc = [100 * float((t.argmax(1) == labt).double().mean()) for t in T]
                loss.setdefault((name, tuple(constants)), []).append([max(acc) - v for v in acc])
            for k in (2, 5):
                unit = float(S.values[o[:k]].mean())
                lams = [c * unit for c in grid]
                W = linear_table("ridge", S, Xt, list(range(CLASSES)), [0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
                add("ridge", W, [0.03, 0.1, 0.3, 1.0, 3.0, 10.0])
                for r in (5, 20, 100, "full"):
                    add(f"PPCA r={r}, likelihood", S.low_rank_scores(Xt, r, lams, True))
                add("PPCA r=5", S.low_rank_scores(Xt, 5, lams))
                add("LFA r=20", lfa_scores(X, lab, CLASSES, Xt, lams))
                rank = torch.stack([((S.values[c][:20] - S.values[c][20:].mean()) * S.vectors[c][:, :20].double() ** 2).sum(1).argsort(descending=True)
                                    for c in range(CLASSES)])
                shared = rank.argsort(1).double()[o[:k]].mean(0).argsort()
                for m in (100, 200, 400):
                    for name, subsets in (("separate", rank[:, :m]), ("shared", shared[:m].expand(CLASSES, -1))):
                        T = torch.empty(len(grid), len(Xt), CLASSES, device="cuda")
                        for c in range(CLASSES):
                            Z = ClassStatistics(X[lab == c][:, subsets[c]], lab[lab == c] * 0, 1)
                            T[:, :, c] = Z.low_rank_scores(Xt[:, subsets[c]], 20, lams)[:, :, 0]
                        add(f"PPCA r=20, {m} features, {name}", T)
        print("repetition", rep, flush=True)
    with open(os.path.join(a.out, "cifar10_other_constants.csv"), "w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["classifier", "constant", "mean loss", "largest loss"])
        for (name, constants), v in loss.items():
            v = torch.tensor(v)
            for c, m, x in zip(constants, v.mean(0), v.max(0).values):
                out.writerow([name, c, round(float(m), 3), round(float(x), 2)])
            print(f"{name:36s} best constant {constants[int(v.mean(0).argmin())]:g}: mean loss {float(v.mean(0).min()):.3f}")


def summary(a):
    """Table S2: loss of accuracy against the constant that is best on the test images, over PPCA r = 20 and r = 100"""
    cases = {}
    for r in csv.DictReader(open(os.path.join(a.out, "cifar10_rules.csv"))):
        cases.setdefault((r["repetition"], r["first task"], r["features"], r["classifier"]), []).append(r)
    print(f"{'':44s} mean final  largest final  mean average   ({sum(k[3].startswith('PPCA') for k in cases)} cases)")
    for name in [*RULES, "(vi) fixed value 10"]:
        v = []
        for (*_, kind), rows in cases.items():
            if kind.startswith("PPCA"):
                pick = next(r for r in rows if (name.split()[0] in r["chosen by"].split() if name in RULES else float(r["constant"]) == FIXED))
                v.append([max(float(r[q]) for r in rows) - float(pick[q]) for q in ("final", "average")])
        print(f"{name:44s} {sum(x[0] for x in v) / len(v):10.2f} {max(x[0] for x in v):14.2f} {sum(x[1] for x in v) / len(v):13.2f}")


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("stage", choices=["rules", "others", "summary"])
    a.add_argument("--weights", help="timm weights of vit_base_patch16_224.augreg_in21k_ft_in1k")
    a.add_argument("--data", default="data")
    a.add_argument("--dinov3", default="features/cifar10_dinov3")
    a.add_argument("--out", default="results/constants")
    a.add_argument("--repetitions", type=int, default=10)
    a = a.parse_args()
    os.makedirs(a.out, exist_ok=True)
    {"rules": rules, "others": others, "summary": summary}[a.stage](a)


if __name__ == "__main__":
    main()
