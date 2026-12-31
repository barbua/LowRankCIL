"""Statistics of the classes, and the classifiers that are compared in the paper.

All scores are "larger is better". The regularization constants are given in units of a mean variance:
  low-rank models, full covariance   mean variance of a feature within a class
  shared covariance, ridge, FeCAM    mean diagonal entry of the matrix that is regularized
"""
import torch


def lfa(Z, rank, iterations=100, floor=None):
    """Latent factor analysis by EM for centered data Z (observations x features). Returns W and the noise variances."""
    C = Z.T @ Z / len(Z)
    l, V = torch.linalg.eigh(C)
    l, V = l.flip(0), V.flip(1)
    noise, one = l[rank:].mean(), torch.eye(rank, device=Z.device, dtype=Z.dtype)
    floor = 1e-4 * float(C.diagonal().mean()) if floor is None else floor
    W, Psi = V[:, :rank] * (l[:rank] - noise).clamp_min(0).sqrt(), noise.expand(len(C)).clone()
    for _ in range(iterations):
        A = W / Psi[:, None]
        b = torch.linalg.solve(one + W.T @ A, A.T)
        bC = b @ C
        W = torch.linalg.solve(one - b @ W + bC @ b.T, bC).T
        Psi = (C.diagonal() - (W * bC.T).sum(1)).clamp_min(floor)
    return W, Psi


class ClassStatistics:
    """Mean, covariance matrix and its eigenvectors for every class, from the training images selected by `use`.

    To save memory, `vectors` limits the number of eigenvectors that are kept, and covariance=False drops the matrices."""

    def __init__(self, X, y, classes, use=None, vectors=None, covariance=True):
        self.d, self.device = X.shape[1], X.device
        n, mean, values, self.vectors, self.cov = [], [], [], [], []
        for c in range(classes):
            Z = X[y == c] if use is None else X[(y == c) & use]
            C = torch.cov(Z.T.double())
            l, V = torch.linalg.eigh(C)
            n.append(len(Z)), mean.append(Z.mean(0)), values.append(l.flip(0).clamp_min(0))
            self.vectors.append(V.flip(1)[:, :vectors].float().clone())
            if covariance:
                self.cov.append(C.float())
        self.n = torch.tensor(n, device=self.device, dtype=torch.float64)
        self.mean, self.values = torch.stack(mean), torch.stack(values)             # eigenvalues in decreasing order

    def scatter(self, classes):
        """Within-class scatter matrix of the given classes."""
        return sum(self.cov[c].double() * (self.n[c] - 1) for c in classes)

    def low_rank_scores(self, Q, rank, lams, logdet=False):
        """PPCA of the given rank ("full": sample covariance matrix) + lambda I. Shape [lambda, image, class]."""
        lam = torch.tensor(lams, device=self.device, dtype=torch.float64)
        out = torch.empty(len(lam), len(Q), len(self.mean), device=self.device)
        r = self.d if rank == "full" else rank
        for c in range(len(self.mean)):
            D, l = Q - self.mean[c], self.values[c]
            P = (D @ self.vectors[c][:, :r]) ** 2
            head = (l[:r, None] + lam).clamp_min(1e-9)
            tail = (l[r:].mean() + lam).clamp_min(1e-9) if r < self.d else torch.ones_like(lam)
            a = (P @ (1 / head).float()).T
            if r < self.d:
                a = a + ((D ** 2).sum(1) - P.sum(1)).clamp_min(0)[None] / tail.float()[:, None]
            if logdet:
                a = a + (head.log().sum(0) + (self.d - r) * tail.log()).float()[:, None]
            out[:, :, c] = -a
        return out

    def linear_weights(self, kind, classes, scatter, constant):
        """Weights and intercepts of the shared-covariance classifier or of ridge regression on one-hot labels."""
        n, M = self.n[classes], self.mean[classes].double()
        one = torch.eye(self.d, device=self.device, dtype=torch.float64)
        if kind == "shared covariance":
            C = scatter / (n.sum() - len(classes))
            W = torch.linalg.solve(C + constant * C.diagonal().mean() * one, M.T)
            return W.float(), -0.5 * (W.T * M).sum(1).float()
        center = (n[:, None] * M).sum(0) / n.sum()
        B = ((M - center) * n[:, None]).T
        G = scatter + B @ (M - center)
        W = torch.linalg.solve(G + constant * G.diagonal().mean() * one, B)
        return W.float(), (n / n.sum() - center @ W).float()


def nearest_mean_scores(mean, Q):
    f = torch.nn.functional.normalize
    return f(Q) @ f(mean).T


def lfa_scores(X, y, classes, Q, lams, rank=20, logdet=False):
    """The rule of the paper for the diagonal-noise model, computed with the r-score. Shape [lambda, image, class]."""
    out = torch.empty(len(lams), len(Q), classes, device=X.device)
    floor = 1e-4 * float(torch.stack([X[y == c].var(0).mean() for c in range(classes)]).mean())
    for c in range(classes):
        Z = X[y == c]
        mean = Z.mean(0)
        W, Psi = lfa((Z - mean).double(), rank, floor=floor)
        for j, lam in enumerate(lams):
            p = (Psi + lam).sqrt()
            U, s, _ = torch.linalg.svd(W / p[:, None], full_matrices=False)
            D = (Q - mean) / p.float()
            out[j, :, c] = ((D @ (U * (s ** 2 / (s ** 2 + 1)).sqrt()).float()) ** 2).sum(1) - (D ** 2).sum(1)
            if logdet:
                out[j, :, c] -= float(2 * p.log().sum() + (1 + s ** 2).log().sum())
    return out


def fecam_scores(X, y, classes, Q, constants, use=None):
    """FeCAM (Goswami et al., NeurIPS 2023), our implementation of Eqs. (7)-(10) with one covariance matrix per class.

    For non-negative features, the square root of the features and additional shrinkage of the off-diagonal entries are
    used, as in the authors' code. Shape [constant, image, class]."""
    d, root = X.shape[1], float(X.min()) >= 0
    f = torch.sqrt if root else (lambda v: v)
    one, Q = torch.eye(d, device=X.device, dtype=torch.float64), f(Q)
    out = torch.empty(len(constants), len(Q), classes)
    for c in range(classes):
        Z = f(X[y == c] if use is None else X[(y == c) & use])
        C, mean = torch.cov(Z.T.double()), Z.mean(0)
        v1, v2 = C.diagonal().mean(), (C.sum() - C.diagonal().sum()) / (d * (d - 1))
        for j, g in enumerate(constants):
            K = C + g * v1 * one + (g * v2 * (1 - one) if root else 0)
            e = K.diagonal().sqrt()
            L = torch.linalg.cholesky(K / e[:, None] / e[None])
            B = torch.linalg.solve_triangular(L, one, upper=False).float()          # inverse of the correlation matrix = B^T B
            out[j, :, c] = -(((Q - mean) @ B.T) ** 2).sum(1).cpu()
    return out
