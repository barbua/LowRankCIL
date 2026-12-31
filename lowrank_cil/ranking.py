"""Rankings of the features of a class by their signal-to-noise ratio (SNR), with four estimators of the factor model.

Each function takes the centered data Z of one class (observations x features, double precision) and returns the SNR of every
feature: the variance explained by the latent factors divided by the unexplained variance.
"""
import torch


def snr_ppca(Z, r=20):
    n, d = Z.shape
    l, V = torch.linalg.eigh(Z.T @ Z / n)
    l, V = l.flip(0), V.flip(1)
    noise = l[r:].sum() / (d - r)
    return ((l[:r] - noise).clamp_min(0) * V[:, :r] ** 2).sum(1) / noise


def snr_lfa(Z, r=20, iterations=20):
    n, d = Z.shape
    one = torch.eye(r, device=Z.device, dtype=Z.dtype)
    S = torch.cov(Z.T) + 0.01 * torch.eye(d, device=Z.device, dtype=Z.dtype)
    U, s, _ = torch.linalg.svd(Z.T, full_matrices=False)
    s = s ** 2                                                                   # starting values as in the CVPR 2025 code
    noise = s[r:].sum() / (d - r)
    W, P = U[:, :r] * (s[:r] - noise).clamp_min(0).sqrt(), noise.expand(d).clone()
    C = Z.T @ Z / n
    for _ in range(iterations):
        A = W / P[:, None]
        b = torch.linalg.solve(one + W.T @ A, A.T)
        bC = b @ C
        W = torch.linalg.solve(one - b @ W + bC @ b.T, bC).T
        P = torch.diagonal(S) - (W * (b @ S).T).sum(1)
    return (W ** 2).sum(1) / P


def snr_elf(Z, r=20, iterations=100, floor=0.01):
    n, d = Z.shape
    U, s, _ = torch.linalg.svd(Z, full_matrices=False)
    G, P = U[:, :r] * s[:r], torch.ones(d, device=Z.device, dtype=Z.dtype)
    old = torch.ones(d, r, device=Z.device, dtype=Z.dtype)
    for _ in range(iterations):
        W = torch.linalg.solve(G.T @ G, G.T @ Z).T
        A = W / P[:, None]
        G = torch.linalg.solve(W.T @ A, (Z @ A).T).T
        U, s, V = torch.linalg.svd(G, full_matrices=False)
        W, G = W @ (V.T * s) / n ** 0.5, U * n ** 0.5
        P = ((Z - G @ W.T) ** 2).mean(0).clamp_min(floor)
        if (old - W).sum().abs() < 0.01:
            break
        old = W
    return (W ** 2).sum(1) / P


def snr_heteropca(Z, r=20, iterations=5):
    n, d = Z.shape
    N, i = torch.cov(Z.T), torch.arange(d, device=Z.device)
    N[i, i] = 0
    for _ in range(iterations):
        l, V = torch.linalg.eigh(N)
        k = l.abs().argsort(descending=True)[:r]
        U = V[:, k]
        N[i, i] = (U ** 2 * l[k]).sum(1)
    G = Z @ U
    return ((U @ (G.T @ G / n)) * U).sum(1) / ((Z - G @ U.T) ** 2).mean(0)


SNR = {"PPCA": snr_ppca, "LFA": snr_lfa, "ELF": snr_elf, "HeteroPCA": snr_heteropca}


def rank_features(X, y, classes, snr):
    """Features of every class in decreasing order of snr(centered data of the class); one row for each class."""
    out = []
    for c in range(classes):
        Z = X[y == c]
        out.append(torch.argsort(snr((Z - Z.mean(0)).double()), descending=True))
    return torch.stack(out)


CONSTANTS = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0]


def selected_accuracy(X, y, classes, Q, labels, ranking, sizes, constants=CONSTANTS):
    """Accuracy of the Mahalanobis classifier with the sample covariance matrix of the selected features + constant * I.
    ranking: one row for each class. Returns {number of features: [accuracy for each constant]}."""
    dev = X.device
    low = {k: torch.full((len(labels), len(constants)), float("inf"), device=dev) for k in sizes}
    arg = {k: torch.zeros(len(labels), len(constants), dtype=torch.long, device=dev) for k in sizes}
    for c in range(classes):
        Z = X[y == c]
        for k in sizes:
            i = ranking[c][:k]
            A = Z[:, i]
            l, V = torch.linalg.eigh(torch.cov(A.T.double()))
            weights = torch.stack([1 / (l.clamp_min(0) + r) for r in constants], 1).float()
            dist = ((Q[:, i] - A.mean(0)) @ V.float()) ** 2 @ weights
            arg[k][dist < low[k]] = c
            torch.minimum(low[k], dist, out=low[k])
    return {k: [100 * float((arg[k][:, j] == labels).double().mean()) for j in range(len(constants))] for k in sizes}
