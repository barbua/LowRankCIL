"""The classifier of the paper in a form that is easy to use in other projects.

    model = LowRankClassifier(rank=20)
    model.add_classes(X0, y0)              # features and labels of the first task; also sets the constant lambda
    model.add_classes(X1, y1)              # new classes; the models of the earlier classes do not change
    labels = model.predict(X)
"""
import torch

from .models import lfa


class LowRankClassifier:
    """Each class has its own model N(mean, W W^T + Psi). An observation is assigned to the class with the smallest
    Mahalanobis distance, computed with W W^T + Psi + lambda I.

    rank    number of latent factors r of each class
    c       lambda = c * (mean variance of a feature within a class, over the classes of the first task)
    model   "ppca" (Psi = sigma^2 I, closed form) or "lfa" (diagonal Psi, EM algorithm)
    """

    def __init__(self, rank=20, c=10.0, model="ppca", device=None):
        if model not in ("ppca", "lfa"):
            raise ValueError("model must be 'ppca' or 'lfa'")
        self.rank, self.c, self.model = rank, c, model
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.lam, self.classes, self.models = None, [], []

    @torch.no_grad()
    def add_classes(self, X, y):
        """Fit one model for each label in y. The data of the earlier classes are not needed."""
        X, y = torch.as_tensor(X, dtype=torch.float32).to(self.device), torch.as_tensor(y).to(self.device)
        new = torch.unique(y).tolist()
        known = set(new) & set(self.classes)
        if known:
            raise ValueError(f"classes {sorted(known)} are already in the model")
        if self.lam is None:
            self.lam = self.c * float(torch.stack([X[y == k].double().var(0).mean() for k in new]).mean())
        for k in new:
            self.models.append(self._fit(X[y == k]))
            self.classes.append(k)
        return self

    def _fit(self, Z):
        """Mean, inverse square root of the noise variances, and the basis B of the r-score: with u = (x - mean) * scale,
        the squared Mahalanobis distance is |u|^2 - |B^T u|^2."""
        mean = Z.mean(0)
        if self.model == "ppca":
            l, V = torch.linalg.eigh(torch.cov(Z.T.double()))
            l, V = l.flip(0).clamp_min(0), V.flip(1)[:, :self.rank]
            noise = l[self.rank:].mean() + self.lam
            signal = l[:self.rank] + self.lam                                   # eigenvalues of the regularized covariance
            B = V * (1 - noise / signal).clamp_min(0).sqrt()
            scale = noise.rsqrt().expand(Z.shape[1])
        else:
            W, Psi = lfa((Z - mean).double(), self.rank)
            scale = (Psi + self.lam).rsqrt()
            U, s, _ = torch.linalg.svd(W * scale[:, None], full_matrices=False)
            B = U * (s ** 2 / (s ** 2 + 1)).sqrt()
        return mean, scale.float(), B.float()

    @torch.no_grad()
    def distances(self, X):
        """Squared Mahalanobis distances, one column for each class in self.classes."""
        X = torch.as_tensor(X, dtype=torch.float32).to(self.device)
        out = torch.empty(len(X), len(self.models), device=self.device)
        for j, (mean, scale, B) in enumerate(self.models):
            u = (X - mean) * scale
            out[:, j] = (u ** 2).sum(1) - ((u @ B) ** 2).sum(1)
        return out

    def predict(self, X):
        return torch.tensor(self.classes, device=self.device)[self.distances(X).argmin(1)]
