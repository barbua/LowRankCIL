"""Quick checks on random data; no GPU and no features needed.  python -m pytest tests   or   python tests/test_classifier.py"""
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil import LowRankClassifier
from lowrank_cil.models import ClassStatistics, lfa, lfa_scores


def data(classes=6, n=80, d=30, seed=0):
    g = torch.Generator().manual_seed(seed)
    X = [torch.randn(d, generator=g) + torch.randn(n, 4, generator=g) @ torch.randn(4, d, generator=g) + torch.randn(n, d, generator=g) for _ in range(classes)]
    return torch.cat(X), torch.arange(classes).repeat_interleave(n)


def direct(X, y, Q, model, r, lam):
    """Mahalanobis distances from the explicit covariance matrices"""
    out = []
    for c in range(int(y.max()) + 1):
        Z = X[y == c].double()
        m = Z.mean(0)
        if model == "ppca":
            l, V = torch.linalg.eigh(torch.cov(Z.T))
            l, V = l.flip(0), V.flip(1)
            s = l[r:].mean()
            C = V[:, :r] @ torch.diag(l[:r] - s) @ V[:, :r].T + s * torch.eye(len(l), dtype=l.dtype)
        else:
            W, P = lfa(Z - m, r)
            C = W @ W.T + torch.diag(P)
        D = Q.double() - m
        out.append((D * torch.linalg.solve(C + lam * torch.eye(len(m), dtype=C.dtype), D.T).T).sum(1))
    return torch.stack(out, 1)


def test_distances_agree_with_the_explicit_covariance():
    X, y = data()
    for model in ("ppca", "lfa"):
        m = LowRankClassifier(rank=5, model=model, device="cpu").add_classes(X, y)
        D = direct(X, y, X[::7], model, 5, m.lam)
        assert torch.allclose(m.distances(X[::7]).double(), D, rtol=1e-3), model


def test_experiment_code_agrees_with_the_classifier():
    X, y = data()
    m = LowRankClassifier(rank=5, device="cpu").add_classes(X, y)
    assert torch.allclose(-ClassStatistics(X, y, 6).low_rank_scores(X, 5, [m.lam])[0], m.distances(X), rtol=1e-3)
    m = LowRankClassifier(rank=5, model="lfa", device="cpu").add_classes(X, y)
    assert torch.allclose(-lfa_scores(X, y, 6, X, [m.lam], rank=5)[0], m.distances(X), rtol=1e-3)


def test_likelihood_uses_the_log_determinant():
    X, y = data()
    S = ClassStatistics(X, y, 6)
    lam, m = 0.7, X[y == 2].double().mean(0)
    W, P = lfa((X[y == 2].double() - m), 5)
    want = torch.linalg.slogdet(W @ W.T + torch.diag(P + lam))[1]
    a, b = [lfa_scores(X, y, 6, X[:3], [lam], rank=5, logdet=v)[0, 0, 2] for v in (False, True)]
    assert abs(float(a - b) - float(want)) < 1e-2
    C = torch.cov(X[y == 2].double().T)
    a, b = [S.low_rank_scores(X[:3], "full", [lam], v)[0, 0, 2] for v in (False, True)]
    assert abs(float(a - b) - float(torch.linalg.slogdet(C + lam * torch.eye(len(C), dtype=C.dtype))[1])) < 1e-2


def test_adding_classes_does_not_change_the_earlier_ones():
    X, y = data()
    first = y < 3
    m = LowRankClassifier(rank=5, device="cpu").add_classes(X[first], y[first])
    before = m.distances(X)
    m.add_classes(X[~first], y[~first])
    assert torch.equal(m.distances(X)[:, :3], before) and len(m.classes) == 6
    assert float((m.predict(X) == y).double().mean()) > 0.9


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("passed:", name)
