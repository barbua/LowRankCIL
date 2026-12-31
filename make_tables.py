"""Print the tables of the paper and of the supplement from the files in results/.  python make_tables.py [--results FOLDER]"""
import argparse
import csv
import os
from statistics import mean

FEATURES = {"cifar100_dinov3": "DINOv3", "cifar100_vitb16": "ViT-B/16", "cifar100_vitb16_adapted": "ViT-B/16, adapted",
            "cifar100_clip": "CLIP, CIFAR-100", "imagenet_clip": "CLIP, ImageNet-1k"}
COMPETITORS = ("shared covariance", "ridge", "FeCAM")                            # reported with the better of two constants
ROWS = {"nearest class mean": "Nearest class mean", "shared covariance": "Shared covariance", "ridge": "Ridge regression", "FeCAM": "FeCAM",
        "full covariance": "Full covariance", "LFA r=20": "LFA, r=20 (ours)", "PPCA r=20": "PPCA, r=20 (ours)", "PPCA r=100": "PPCA, r=100 (ours)"}


def read(path):
    """{(classifier, protocol, steps, published order?): (average, final)}, means over the class orders"""
    if not os.path.exists(path):
        return {}
    v = {}
    for r in csv.DictReader(open(path)):
        v.setdefault((r["classifier"], r["protocol"], int(r["steps"]), int(r["order"]) < 0), []).append((float(r["average"]), float(r["final"])))
    return {k: (mean(x[0] for x in a), mean(x[1] for x in a)) for k, a in v.items()}


def better(fixed, held):
    """For the competitors, the procedure with the higher mean final accuracy, for each protocol"""
    out = dict(fixed)
    for name in COMPETITORS:
        for protocol in ("half-base", "equal"):
            k = [x for x in held if x[:2] == (name, protocol) and not x[3] and x in fixed]
            if k and mean(held[x][1] for x in k) >= mean(fixed[x][1] for x in k):
                out.update({x: a for x, a in held.items() if x[:2] == (name, protocol)})
    return out


def show(title, head, rows):
    print("\n" + title + "\n" + "-" * len(title))
    w = max(len(r[0]) for r in rows) + 2
    print(" " * w + " ".join(f"{h:>8s}" for h in head))
    for name, *v in rows:
        print(f"{name:{w}s}" + " ".join(f"{x:8.2f}" if isinstance(x, float) else f"{x or '--':>8s}" for x in v))


def pair(d, key):
    return d.get(key, (None, None))


def incremental(root):
    fixed = {f: read(os.path.join(root, "fixed", f + ".csv")) for f in FEATURES}
    held = {f: read(os.path.join(root, "held_out", f + ".csv")) for f in FEATURES}
    best = {f: better(fixed[f], held[f]) for f in FEATURES}
    for f in FEATURES:
        if fixed[f]:
            show(f"Table I, {FEATURES[f]}: half-base protocol, average and final accuracy", ["avg 10", "final 10", "avg 5", "final 5"],
                 [(n, *pair(best[f], (k, "half-base", 10, False)), *pair(best[f], (k, "half-base", 5, False))) for k, n in ROWS.items() if (k, "half-base", 10, False) in best[f]])
    for f in ("cifar100_vitb16", "cifar100_vitb16_adapted", "cifar100_dinov3"):
        if fixed[f]:
            show(f"Table II, {FEATURES[f]}: equal tasks; published class order, then mean over random orders", ["avg 10", "final 10", "avg 5", "final 5"] * 2,
                 [(n, *(x for o in (True, False) for s in (10, 5) for x in pair(best[f], (k, "equal", s, o)))) for k, n in ROWS.items() if (k, "equal", 10, True) in best[f]])
    sets = [f for f in FEATURES if f != "cifar100_vitb16_adapted" and fixed[f]]
    get = lambda f, k: pair(fixed[f], (k, "half-base", 10, False))[1]
    show("Table III: final accuracy for every rank, half-base; distance (MD) and likelihood (+ld): " + ", ".join(FEATURES[f] for f in sets), ["MD", "+ld"] * len(sets),
         [(n, *(get(f, k + s) for f in sets for s in ("", ", likelihood"))) for n, k in
          [(str(r), f"PPCA r={r}") for r in (0, 1, 2, 5, 10, 20, 50, 100)] + [("full", "full covariance"), ("LFA, 20", "LFA r=20")]])
    sets = [f for f in ("cifar100_dinov3", "cifar100_vitb16") if fixed[f]]
    rows = [(f"{m} {s}", *(x for f in sets for p in ("half-base", "equal") for x in pair(fixed[f], (f"PPCA r=20, {m} features, {s}", p, 10, False))))
            for m in (100, 200, 400) for s in ("separate", "shared")]
    rows.append(("all", *(x for f in sets for p in ("half-base", "equal") for x in pair(fixed[f], ("PPCA r=20", p, 10, False)))))
    show("Table VI: PPCA r=20 on selected features; half-base and equal tasks (10 steps) for " + ", ".join(FEATURES[f] for f in sets), ["average", "final"] * 2 * len(sets), rows)
    kinds = ["PPCA r=20", "PPCA r=100", "FeCAM", "shared covariance", "ridge"]
    head = [h for k in ("PPCA20", "PPCA100", "FeCAM", "shared", "ridge") for h in (k, "fixed")]
    for title, keys in (("half-base", [("half-base", 10, False)]), ("equal tasks, published order", [("equal", 10, True), ("equal", 5, True)]),
                        ("equal tasks, random orders", [("equal", 10, False), ("equal", 5, False)])):
        rows = [(f"{FEATURES[f]}, {q[1]} {'steps' if q[0] == 'half-base' else 'tasks'}", *(pair(d[f], (k, *q))[1] for k in kinds for d in (held, fixed)))
                for q in keys for f in FEATURES if fixed[f] and held[f] and (kinds[0], *q) in fixed[f] and (q[0] == "half-base" or "clip" not in f)]
        if rows:
            show(f"Table S3, {title}: final accuracy with the constant chosen on held-out images, and fixed", head, rows)


SIZES, METHODS = [1024, 1000, 800, 600, 400, 200], ["FSA", "TISP", "ELF", "HeteroPCA", "LFA", "PPCA"]


def selection_results(path):
    """{(method, number of features): test accuracy with the constant or learning rate that is best on the validation images}"""
    acc, out, times = {}, {}, {}
    for r in csv.DictReader(open(path)):
        if r["part"] == "fit time":
            times[r["method"]] = float(r["seconds"])
        else:
            acc.setdefault((r["method"], int(r["k"])), {}).setdefault(r["part"], []).append(float(r["accuracy"]))
    for m in METHODS:
        for k in SIZES:
            a = acc.get(("PPCA" if k == 1024 and m not in ("FSA", "TISP") else m, k), {})    # the SNR methods coincide with all features
            v = {p.split("=")[1]: x[0] for p, x in a.items() if p.startswith("validation")}
            test = {p.split("=")[1]: x for p, x in a.items() if p.startswith("test")}
            if v and max(v, key=v.get) in test:
                out[m, k] = mean(test[max(v, key=v.get)])
    return out, times


def selection(root):
    for f, name in (("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("imagenet", "ImageNet-1k")):
        path = os.path.join(root, "selection", f + ".csv")
        if os.path.exists(path):
            a, times = selection_results(path)
            show(f"Table IV, {name}: accuracy with selected features", [str(k) for k in SIZES], [(m, *(a.get((m, k)) for k in SIZES)) for m in METHODS])
            print("time to fit and rank all classes:", ", ".join(f"{m} {t:.0f} s" for m, t in times.items()))
    for f, name in (("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("imagenet", "ImageNet-1k")):
        path = os.path.join(root, "selection", f"simple_{f}.csv")
        if os.path.exists(path):
            a = list(csv.DictReader(open(path)))
            g = lambda n: [mean(float(r["test"]) for r in a if r["quantity"] == "accuracy" and r["method"].startswith(n) and r["k"] == k) for k in ("200", "400")]
            show(f"Table V, {name}: simpler rankings", ["200", "400"], [(n, *g(n)) for n in ("random", "variance", "PPCA", "shared PPCA")])
            low = [r for r in a if r["quantity"] == "low-rank classifier"]
            print("PPCA r=20 as the classifier, all features: " + ", ".join(f"{float(r['test']):.2f} with constant {float(r['constant']):g}" for r in low))


def simulations(root):
    path = os.path.join(root, "simulations", "errors.csv")
    if os.path.exists(path):
        a = {(r["method"], r["irrelevant features"], r["n"]): float(r["recovery %"]) for r in csv.DictReader(open(path))}
        show("Table S1: relevant features recovered (%), for each number of irrelevant features", ["50", "100", "300", "1000"],
             [(f"{m}, {d}", *(a[m, d, n] for n in ("50", "100", "300", "1000"))) for m in ("PPCA", "LFA", "ELF", "HeteroPCA") for d in ("10", "50", "100")])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"))
    root = p.parse_args().results
    incremental(root)
    selection(root)
    simulations(root)
    print("\nTable S2: python experiments/choose_constants_cifar10.py summary")
