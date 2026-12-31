"""Simulated data of the supplement, and the four estimators for many data sets at once.

Every estimator takes scaled data X [data set, observation, feature] and returns the signal variances (W W^T)_ii and the noise
variances of all features. No noise variance of LFA, ELF and HeteroPCA is allowed to fall below `floor`.
With trace=f, f(signal, noise) is called after every iteration.
"""
import torch

device, dtype = "cuda" if torch.cuda.is_available() else "cpu", torch.float64
SNR = torch.arange(10, device=device, dtype=dtype) / 10 + 0.5                    # of the 10 relevant features
FLOOR = 0.1


def make_data(runs, n, irrelevant, seed, r=3, noise=None):
    """10 relevant features with SNR 0.5, 0.6, ..., 1.4 and `irrelevant` features without signal; centered data.
    noise: one noise variance for all features instead (data from the PPCA model)."""
    g = torch.Generator(device).manual_seed(seed)

    def normal(*shape):
        return torch.randn(*shape, generator=g, device=device, dtype=dtype)
    W = torch.zeros(runs, 10 + irrelevant, r, device=device, dtype=dtype)
    W[:, :10] = normal(runs, 10, r)
    signal = (W ** 2).sum(2)
    if noise is None:
        psi = r / 1.4 + (r / 0.5 - r / 1.4) * torch.rand(runs, 10 + irrelevant, generator=g, device=device, dtype=dtype)
        psi[:, :10] = signal[:, :10] / SNR
    else:
        psi = torch.full((runs, 10 + irrelevant), float(noise), device=device, dtype=dtype)
    X = normal(runs, n, r) @ W.mT + normal(runs, n, 10 + irrelevant) * psi.sqrt()[:, None]
    return X - X.mean(1, keepdim=True), signal, psi


def leading(S, r):
    l, V = torch.linalg.eigh(S)
    return l.flip(-1), V.flip(-1)[..., :r]


def ppca(X, r=3):
    l, V = leading(X.mT @ X / X.shape[1], r)
    noise = l[:, r:].mean(1)
    return (V ** 2 * (l[:, :r] - noise[:, None]).clamp_min(0)[:, None]).sum(2), noise[:, None].expand(-1, X.shape[2])


def lfa(X, r=3, iterations=2000, floor=FLOOR, trace=None):
    S = X.mT @ X / X.shape[1]
    diagonal, one = torch.diagonal(S, dim1=1, dim2=2), torch.eye(r, device=device, dtype=dtype)
    l, V = leading(S, r)
    W = V * l[:, None, :r]
    P = (diagonal - (V ** 2 * l[:, None, :r]).sum(2)).clamp_min(floor)
    for _ in range(iterations):
        A = W / P[..., None]
        b = torch.linalg.solve(one + W.mT @ A, A.mT)
        bS = b @ S
        W = torch.linalg.solve(one - b @ W + bS @ b.mT, bS).mT
        P = (diagonal - (W * bS.mT).sum(2)).clamp_min(floor)
        if trace:
            trace((W ** 2).sum(2), P)
    return (W ** 2).sum(2), P


def elf(X, r=3, iterations=100, floor=FLOOR, trace=None):
    n = X.shape[1]
    U, s, _ = torch.linalg.svd(X, full_matrices=False)
    G, P = U[..., :r] * s[:, None, :r], torch.ones(X.shape[0], X.shape[2], device=device, dtype=dtype)
    for _ in range(iterations):
        W = torch.linalg.solve(G.mT @ G, G.mT @ X).mT
        A = W / P[..., None]
        G = torch.linalg.solve(W.mT @ A, (X @ A).mT).mT
        U, s, V = torch.linalg.svd(G, full_matrices=False)
        W, G = W @ (V.mT * s[:, None]) / n ** 0.5, U * n ** 0.5
        P = ((X - G @ W.mT) ** 2).mean(1).clamp_min(floor)
        if trace:
            trace((W ** 2).sum(2), P)
    return (W ** 2).sum(2), P


def heteropca(X, r=3, iterations=300, floor=FLOOR, trace=None):
    n, d = X.shape[1:]
    N, i = X.mT @ X / (n - 1), torch.arange(d, device=device)
    N[:, i, i] = 0

    def estimates(U):
        G = X @ U
        return ((U @ (G.mT @ G / n)) * U).sum(2), ((X - G @ U.mT) ** 2).mean(1).clamp_min(floor)

    def largest(N):                                                              # by absolute value
        l, V = torch.linalg.eigh(N)
        k = l.abs().argsort(1, descending=True)[:, :r]
        return torch.gather(l, 1, k), torch.gather(V, 2, k[:, None].expand(-1, d, -1))
    for _ in range(iterations):
        l, U = largest(N)
        new = (U ** 2 * l[:, None]).sum(2)
        converged = float(((new - N[:, i, i]) ** 2).sum(1).max()) < 0.01
        N[:, i, i] = new
        if trace:
            trace(*estimates(U))
        elif converged:
            break
    return estimates(U if trace else largest(N)[1])


ESTIMATORS = {"PPCA": ppca, "LFA": lfa, "ELF": elf, "HeteroPCA": heteropca}


def estimate(X):
    """All estimators on features divided by their standard deviations; results in the units of the data"""
    variance = X.var(1)
    Y = X / variance.sqrt()[:, None]
    return {m: tuple(v * variance for v in f(Y)) for m, f in ESTIMATORS.items()}
