"""Draw the figures of the paper and of the supplement from the files in results/.  python make_figures.py [--out figures]"""
import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D

from make_tables import METHODS, SIZES, selection_results

HERE = os.path.dirname(os.path.abspath(__file__))
plt.rcParams.update({"font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8,
                     "legend.frameon": False, "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.axisbelow": True})
STYLE = {"PPCA": ("#D55E00", "o", "-"), "LFA": ("#6B6B6B", "o", "--"), "ELF": ("#B0578D", "v", "-"), "HeteroPCA": ("#009E73", "^", "-.")}
LABEL = {"err signal": "Mean absolute error,\nsignal variances", "err noise": "Mean absolute error,\nnoise variances", "err SNR": "Mean absolute error,\nSNRs"}


def panels(height=2.45):
    fig, axs = plt.subplots(1, 3, figsize=(7.0, height), layout="constrained")
    for ax, l in zip(axs, "abc"):
        ax.set_title(f"({l})", loc="left", fontsize=9)
        ax.grid(axis="y", color="#E8E8E8", lw=0.6)
    return fig, axs


def accuracy(results, path):
    """Figure 1: accuracy against the number of selected features"""
    style = {"FSA": ("#0072B2", "s", "--"), "TISP": ("#56B4E9", "D", "--"), "ELF": ("#CC79A7", "v", "-"),
             "HeteroPCA": ("#009E73", "^", "-"), "LFA": ("#7F7F7F", "o", "-"), "PPCA": ("#D55E00", "o", "-")}
    fig, axes = plt.subplots(1, 3, figsize=(7.16, 2.35))
    for ax, (f, name) in zip(axes, (("cifar10", "CIFAR-10"), ("cifar100", "CIFAR-100"), ("imagenet", "ImageNet"))):
        a, _ = selection_results(os.path.join(results, "selection", f + ".csv"))
        ax.set_title(name, loc="left")
        ax.set_xlabel("Number of selected features")
        ax.set_xticks([200, 400, 600, 800, 1024])
        ax.grid(axis="y", color="#E5E5E5", lw=0.6)
        for m in METHODS:
            c, marker, line = style[m]
            k = [k for k in sorted(SIZES) if (m, k) in a]
            ax.plot(k, [a[m, i] for i in k], color=c, marker=marker, ls=line, lw=1.2, ms=3.6, mfc="white" if m in ("LFA", "FSA", "TISP") else c, label=m)
        ax.margins(0.05)
    axes[0].set_ylabel("Test accuracy (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=6, handlelength=2.6, fontsize=7)
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path)


def iterations(results, path):
    """Figure S1: errors after every iteration, and the SNRs after the last one"""
    read = lambda n: list(csv.DictReader(open(os.path.join(results, "simulations", n))))
    fig, axs = panels()
    rows = read("iterations.csv")
    for ax, k in zip(axs, ("err signal", "err noise")):
        for m, (c, _, line) in STYLE.items():
            q = [r for r in rows if r["method"] == m and int(r["iteration"]) <= 100]
            ax.plot([int(r["iteration"]) for r in q], [float(r[k]) for r in q], color=c, ls=line, lw=1.4)
        ax.set(xlabel="Iteration", ylabel=LABEL[k], xlim=(0, 101), ylim=(0, None))
    ax, q = axs[2], read("iterations_snr.csv")
    x, true = [int(r["feature"]) for r in q], [float(r["true"]) for r in q]
    forward = lambda v: np.where(np.asarray(v, float) <= 10.5, v, 10.5 + (np.asarray(v, float) - 10.5) * 0.08)     # features after the tenth: compressed
    backward = lambda v: np.where(np.asarray(v, float) <= 10.5, v, 10.5 + (np.asarray(v, float) - 10.5) / 0.08)
    ax.set_xscale("function", functions=(forward, backward))
    ax.axvline(10.5, color="#BBBBBB", lw=0.8)
    for m, (c, marker, _) in STYLE.items():
        for part, size, edge in ((slice(0, 10), 4, 0.9), (slice(10, None), 2, 0.6)):
            ax.plot(x[part], [float(r[m]) for r in q[part]], ls="", marker=marker, ms=size, color=c, mfc="white" if m == "LFA" else c, mew=edge)
    for part in (slice(0, 10), slice(10, None)):
        ax.plot(x[part], true[part], color="black", lw=1.4, zorder=1)
    ax.set_yscale("symlog", linthresh=0.1, linscale=0.5)
    ax.set_yticks([0, 0.1, 1, 10], ["0", "0.1", "1", "10"])
    ax.set_xticks([1, 5, 10, 60, 110], ["1", "5", "10", "60", "110"])
    ax.minorticks_off()
    ax.set(xlim=(0.4, 113), ylim=(-0.02, 16), xlabel="Feature", ylabel="SNR")
    h = [Line2D([], [], color=c, ls=line, lw=1.4, marker=marker, ms=4, mfc="white" if m == "LFA" else c) for m, (c, marker, line) in STYLE.items()]
    fig.legend(h + [Line2D([], [], color="black", lw=1.4)], [*STYLE, "True SNR"], loc="outside lower center", ncols=5, handlelength=2.8)
    fig.savefig(path)


def errors(results, path):
    """Figure S2: errors against the number of observations, with 95% confidence intervals"""
    fig, axs = panels()
    rows = [r for r in csv.DictReader(open(os.path.join(results, "simulations", "errors.csv"))) if r["irrelevant features"] == "100"]
    for ax, k in zip(axs, LABEL):
        for m, (c, marker, line) in STYLE.items():
            q = [r for r in rows if r["method"] == m]
            ax.errorbar([int(r["n"]) for r in q], [float(r[k]) for r in q], yerr=[1.96 * float(r[k + " se"]) for r in q], color=c, marker=marker,
                        ls=line, lw=1.2, ms=4, mfc="white" if m == "LFA" else c, elinewidth=0.8, label=m)
        ax.set_xscale("log")
        ax.set_xticks([50, 100, 300, 500, 1000], ["50", "100", "300", "500", "1000"])
        ax.minorticks_off()
        ax.set(xlim=(43, 1170), ylim=(0, None), xlabel="Number of observations $n$", ylabel=LABEL[k])
    h, l = axs[0].get_legend_handles_labels()
    fig.legend([v[0] for v in h], l, loc="outside lower center", ncols=4, handlelength=2.8)
    fig.savefig(path)


def rate(results, path):
    """Figure S3: error of the PPCA signal variances against n, and a line of slope -1/2"""
    q = list(csv.DictReader(open(os.path.join(results, "simulations", "ppca_rate.csv"))))
    n, e = np.array([float(r["n"]) for r in q]), np.array([float(r["err signal"]) for r in q])
    fig, ax = plt.subplots(figsize=(3.5, 2.6), layout="constrained")
    ax.loglog(n, e, color=STYLE["PPCA"][0], marker="o", ms=4, lw=1.4, label="PPCA")
    ax.loglog(n, 0.7 * e[-1] * (n / n[-1]) ** -0.5, color="black", ls="--", lw=1, label="slope $-1/2$")
    ax.grid(color="#E8E8E8", lw=0.6)
    ax.set(xlabel="Number of observations $n$", ylabel="Mean absolute error,\nsignal variances")
    ax.legend()
    fig.savefig(path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", default=os.path.join(HERE, "results"))
    p.add_argument("--out", default=os.path.join(HERE, "figures"))
    p.add_argument("--format", default="pdf", choices=["pdf", "png", "svg"])
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)
    plt.rcParams["savefig.dpi"] = 300
    for name, f in (("figure1_accuracy", accuracy), ("figureS1_iterations", iterations), ("figureS2_errors", errors), ("figureS3_ppca_rate", rate)):
        f(a.results, os.path.join(a.out, f"{name}.{a.format}"))
        print("wrote", f"{name}.{a.format}")
