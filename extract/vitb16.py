"""CIFAR-100 features of the ViT-B/16 pre-trained on ImageNet-21k and fine-tuned on ImageNet-1k (768 values).

  python extract/vitb16.py --weights weights/vitb16.safetensors --data data --out features/cifar100_vitb16

Images are resized to 256, cropped to 224 and scaled to [0, 1], without further normalization; the feature is the class token
after the final layer norm. The nearest class mean should reach 76.24%, as SimpleCIL in the literature (76.21%).
"""
import argparse
import json
import os
import sys

import numpy as np
import timm
import torch
import torchvision
from torchvision import transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import save_class
from lowrank_cil.vit import MODEL, load_weights

a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
a.add_argument("--weights", required=True)
a.add_argument("--data", default="data")
a.add_argument("--out", default="features/cifar100_vitb16")
a = a.parse_args()
net = timm.create_model(MODEL, pretrained=False, num_classes=0)
net.load_state_dict(load_weights(a.weights))
net.cuda().eval()
tf = T.Compose([T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor()])
sets = {}
for train, part in ((True, "Train"), (False, "Test")):
    ds = torchvision.datasets.CIFAR100(a.data, train=train, transform=tf, download=True)
    y, x = np.array(ds.targets), []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
        for i in range(0, len(ds), 250):
            x.append(net(torch.stack([ds[j][0] for j in range(i, min(i + 250, len(ds)))]).cuda()).float().cpu())
    x = torch.cat(x)
    for c, name in enumerate(ds.classes):
        index = np.flatnonzero(y == c)
        save_class(os.path.join(a.out, part), c, name, x[index].numpy(), index)
    sets[part] = x, torch.from_numpy(y)
json.dump(dict(model="timm " + MODEL, preprocessing="resize 256, crop 224, values in [0, 1]", feature="class token"),
          open(os.path.join(a.out, "settings.json"), "w"), indent=1)
(x, y), (xt, yt) = sets["Train"], sets["Test"]
f = torch.nn.functional.normalize
mean = torch.stack([x[y == c].mean(0) for c in range(100)])
print(f"nearest class mean: {100 * float(((f(xt) @ f(mean).T).argmax(1) == yt).double().mean()):.2f}%")
