"""Adapt a ViT-B/16 on the first task of CIFAR-100, fix it, and save the features of all images.

  python experiments/adapt_first_task.py --weights weights/vitb16.safetensors --data data --out features/adapted

Runs the 15 class orders of the paper: the published order and 5 random ones for 10 and 5 equal tasks, and 3 random ones
for the half-base protocol (about 4, 8 and 20 minutes for each order on an RTX 5080 Laptop GPU). Finished orders are skipped.
Evaluate the features with experiments/class_incremental.py --adapted features/adapted.
The network is trained on 90% of the images of the first task; the other 10% are only used by --constants held-out.
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import held_out_mask
from lowrank_cil.protocols import class_order
from lowrank_cil.vit import adapt, cifar, extract

RUNS = {"eq10": (10, [-1, 0, 1, 2, 3, 4]), "eq5": (20, [-1, 0, 1, 2, 3, 4]), "half": (50, [0, 1, 2])}


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--weights", required=True, help="timm weights of vit_base_patch16_224.augreg_in21k_ft_in1k")
    a.add_argument("--data", default="data", help="folder of CIFAR-100")
    a.add_argument("--out", default="features/adapted")
    a.add_argument("--protocols", nargs="+", choices=list(RUNS), default=list(RUNS))
    a.add_argument("--orders", type=int, nargs="+", help="only these class orders")
    a = a.parse_args()
    torch.backends.cudnn.benchmark = True
    os.makedirs(a.out, exist_ok=True)
    (images, y), (test, yt) = cifar("CIFAR100", a.data, True), cifar("CIFAR100", a.data, False)
    use = ~held_out_mask(len(y))
    for protocol in a.protocols:
        size, orders = RUNS[protocol]
        for number in a.orders or orders:
            path = os.path.join(a.out, f"{protocol}_order{number}.pt")
            if os.path.exists(path):
                continue
            o = class_order(100, number)
            print(path, flush=True)
            net = adapt(a.weights, images, y, o[:size], use, 1000 + number)
            f, ft = extract(net, images, True), extract(net, test, True)
            torch.save(dict(train=f.half().cpu(), test=ft.half().cpu(), y=y.cpu(), yt=yt.cpu(), order=o.cpu()), path + ".tmp")
            os.replace(path + ".tmp", path)


if __name__ == "__main__":
    main()
