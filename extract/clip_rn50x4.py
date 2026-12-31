"""Features of the image encoder of CLIP RN50x4, the network used by PPCA-CLIP (Wang and Barbu, 2023).

  python extract/clip_rn50x4.py --weights weights/RN50x4.pt --dataset cifar100 --data data --out features/cifar100_clip
  python extract/clip_rn50x4.py --weights weights/RN50x4.pt --dataset imagefolder --data /path/to/imagenet \\
         --out features/imagenet_clip                           (expects the folders train/ and val/, one folder per class)

CIFAR-100: images resized to 144 x 144; output of the last convolutional stage, averaged over the positions (2560 values).
ImageNet:  images resized and cropped to 288 x 288; output of the attention pooling (640 values).
RN50x4.pt is the file of OpenAI (https://github.com/openai/CLIP); its checksum is verified.
"""
import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision
from torchvision import transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.clip_model import build_model
from lowrank_cil.features import save_class

SHA256 = "7e526bd135e493cef0776de27d5f42653e6b4c8bf9e0f653bb11773263205fdd"


def transform(size):
    return T.Compose([T.Resize(size, T.InterpolationMode.BICUBIC), T.CenterCrop(size), T.Lambda(lambda im: im.convert("RGB")), T.ToTensor(),
                      T.Normalize((0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711))])


def load_clip(path):
    if hashlib.sha256(open(path, "rb").read()).hexdigest() != SHA256:
        raise SystemExit("the weight file does not have OpenAI's checksum: the download is incomplete, or it is another file")
    return build_model(torch.jit.load(path, map_location="cpu").state_dict()).visual.cuda().eval()


@torch.inference_mode()
def features(net, x, attention):
    x = x.to("cuda", net.conv1.weight.dtype)
    for conv, bn in ((net.conv1, net.bn1), (net.conv2, net.bn2), (net.conv3, net.bn3)):
        x = torch.relu(bn(conv(x)))
    x = net.layer4(net.layer3(net.layer2(net.layer1(net.avgpool(x)))))
    return (net.attnpool(x) if attention else net.avgpool(net.avgpool(x)).squeeze((2, 3))).float().cpu()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--weights", required=True)
    a.add_argument("--dataset", choices=["cifar100", "imagefolder"], required=True)
    a.add_argument("--data", default="data")
    a.add_argument("--out", required=True)
    a.add_argument("--batch", type=int, default=100)
    a.add_argument("--classes", type=int, help="only the first classes, for a test")
    a = a.parse_args()
    net, imagenet = load_clip(a.weights), a.dataset == "imagefolder"
    size = 288 if imagenet else 144
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model="CLIP RN50x4", weight_sha256=SHA256, dataset=a.dataset, size=size, feature="attention pooling" if imagenet else "last stage, average pooling"),
              open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    for part in ("Train", "Test"):
        train = part == "Train"
        ds = torchvision.datasets.ImageFolder(os.path.join(a.data, "train" if train else "val"), transform(size)) if imagenet else \
            torchvision.datasets.CIFAR100(a.data, train=train, transform=transform(size), download=True)
        y, folder, t, n = np.array(ds.targets), os.path.join(a.out, part), time.time(), 0
        for c, name in enumerate(ds.classes[:a.classes]):
            if os.path.isdir(folder) and any(g.startswith(f"{c:04d}_") and g.endswith(".mat") for g in os.listdir(folder)):
                continue
            index = np.flatnonzero(y == c)
            x = [features(net, torch.stack([ds[j][0] for j in index[i:i + a.batch]]), imagenet) for i in range(0, len(index), a.batch)]
            save_class(folder, c, name, torch.cat(x).numpy(), index)
            n += len(index)
            print(f"{part} {c + 1}/{len(ds.classes)} {name}: {n / (time.time() - t):.0f} images/s", flush=True)


if __name__ == "__main__":
    main()
