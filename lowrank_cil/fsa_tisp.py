"""Feature Selection with Annealing (FSA, Barbu et al., 2016) and TISP with hard thresholding (She, 2009), for a linear
softmax classifier. Both select one subset of the features for all classes, by the norms of the weights."""
import math
import time

import torch
from torch import nn


def kept_features(d, k, epoch, epochs, mu):
    """Number of features that FSA keeps after `epoch`."""
    return int(math.floor(k + (d - k) * max(0.0, (epochs - 2 * epoch) / (2 * epoch * mu + epochs))))


def fit(X, y, method, k, lr, epochs=30, mu=20.0, batch=128, refit=5, seed=0, index=None):
    """Train with k selected features on standardized features X. Returns the linear layer and the time in seconds.

    index: row numbers of the training images to use (default: all). The batch size doubles every 10 epochs.
    FSA removes features permanently. TISP keeps the k features with the largest norms after every epoch, and its
    support is fixed for the last `refit` epochs."""
    if method not in ("FSA", "TISP"):
        raise ValueError(method)
    torch.manual_seed(seed)
    d, dev = X.shape[1], X.device
    index = torch.arange(len(X)) if index is None else index.cpu()
    net = nn.Linear(d, int(y.max()) + 1).to(dev)
    optimizer, loss = torch.optim.Adam(net.parameters(), lr=lr), nn.CrossEntropyLoss()
    keep = torch.ones(d, dtype=torch.bool, device=dev)
    frozen, start = method == "FSA", time.time()
    for e in range(epochs):
        order, mask = index[torch.randperm(len(index))].to(dev), keep.to(net.weight.dtype)
        for i in range(0, len(order), batch):
            j = order[i:i + batch]
            optimizer.zero_grad()
            loss(net(X[j]), y[j]).backward()
            optimizer.step()
            if frozen:
                with torch.no_grad():
                    net.weight.mul_(mask)
        if not (method == "TISP" and frozen):
            with torch.no_grad():
                keep = torch.zeros_like(keep)
                keep[torch.topk((net.weight ** 2).sum(0), kept_features(d, k, e, epochs, mu) if method == "FSA" else k).indices] = True
                net.weight[:, ~keep] = 0
        if method == "TISP" and e >= epochs - refit - 1:
            frozen = True
        if (e + 1) % 10 == 0:
            batch *= 2
    return net, time.time() - start


@torch.no_grad()
def accuracy(net, X, y, batch=8192):
    return 100 * sum(int((net(X[i:i + batch]).argmax(1) == y[i:i + batch]).sum()) for i in range(0, len(y), batch)) / len(y)
