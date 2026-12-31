"""Class orders and the two class-incremental protocols."""
from dataclasses import dataclass

import numpy as np
import torch

PUBLISHED = -1          # number of the class order used for the published results (numpy, seed 1993)


@dataclass
class Plan:
    protocol: str       # "half-base" or "equal"
    steps: int
    order: int
    seen: list          # classes seen after each task; seen[0] is the first task

    @property
    def first(self):
        return self.seen[0]


def class_order(classes, number, device="cuda"):
    if number == PUBLISHED:
        return torch.from_numpy(np.random.RandomState(1993).permutation(classes)).to(device)
    return torch.randperm(classes, generator=torch.Generator().manual_seed(number)).to(device)


def half_base(o, number, steps=(10, 5)):
    """Half of the classes first, the others in 10 or 5 steps."""
    n = len(o)
    return [Plan("half-base", s, number, [o[:n // 2 + n // (2 * s) * t] for t in range(s + 1)]) for s in steps]


def equal_tasks(o, number, tasks=(10, 5)):
    n = len(o)
    return [Plan("equal", s, number, [o[:n // s * (t + 1)] for t in range(s)]) for s in tasks]


def all_plans(classes, orders, device="cuda"):
    """Half-base for `orders` random orders and, for 100 classes, equal tasks also for the published order."""
    o = {i: class_order(classes, i, device) for i in range(orders)}
    plans = [p for i in o for p in half_base(o[i], i)]
    if classes == 100:
        plans += equal_tasks(class_order(classes, PUBLISHED, device), PUBLISHED)
        plans += [p for i in o for p in equal_tasks(o[i], i)]
    return plans


def accuracy(scores, labels, classes):
    """Percentage of the test images of `classes` that get the highest score for their class among `classes`."""
    s = torch.isin(labels, classes)
    return 100 * float((classes[scores[s][:, classes].argmax(1)] == labels[s]).double().mean())
