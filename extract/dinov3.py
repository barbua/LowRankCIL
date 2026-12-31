"""DINOv3 ViT-L/16 features (1024 values) of CIFAR-10, CIFAR-100 or ImageNet-1k.

  python extract/dinov3.py --model weights/dinov3_vitl16.pth --dataset cifar100 --data data --out features/cifar100_dinov3
  python extract/dinov3.py --model weights/dinov3_vitl16.pth --dataset imagefolder --data /path/to/imagenet \\
         --out features/imagenet_dinov3                         (expects the folders train/ and val/, one folder per class)

The shorter side of the image is resized to 256 pixels and the central 224 x 224 pixels are used; the feature is the class
token after the final layer norm. --model is the weight file dinov3_vitl16_pretrain_lvd1689m (.pth or .safetensors), or a
folder in the Hugging Face format. Classes that are already saved are skipped.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torchvision
from torchvision import transforms as T

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from lowrank_cil.features import save_class

TF = T.Compose([T.Lambda(lambda im: im.convert("RGB")), T.Resize(256, T.InterpolationMode.BICUBIC), T.CenterCrop(224), T.ToTensor(),
                T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))])


def load_model(path):
    if os.path.isdir(path):
        from transformers import AutoModel
        net = AutoModel.from_pretrained(path, local_files_only=True).cuda().eval()
        return lambda x: net(x).pooler_output
    import timm
    return timm.create_model("vit_large_patch16_dinov3", pretrained=True, num_classes=0, global_pool="token",
                             dynamic_img_size=True, pretrained_cfg_overlay=dict(file=path)).cuda().eval()


def main():
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("--model", required=True)
    a.add_argument("--dataset", choices=["cifar10", "cifar100", "imagefolder"], required=True)
    a.add_argument("--data", default="data")
    a.add_argument("--out", required=True)
    a.add_argument("--batch", type=int, default=16)
    a.add_argument("--classes", type=int, help="only the first classes, for a test")
    a = a.parse_args()
    f = load_model(a.model)
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(model="DINOv3 ViT-L/16 (LVD-1689M)", dataset=a.dataset, preprocessing="resize 256, crop 224", feature="class token"),
              open(os.path.join(a.out, "settings.json"), "w"), indent=1)
    for part in ("Train", "Test"):
        train = part == "Train"
        if a.dataset == "imagefolder":
            ds = torchvision.datasets.ImageFolder(os.path.join(a.data, "train" if train else "val"), TF)
        else:
            ds = getattr(torchvision.datasets, a.dataset.upper())(a.data, train=train, transform=TF, download=True)
        y, folder, t, n = np.array(ds.targets), os.path.join(a.out, part), time.time(), 0
        for c, name in enumerate(ds.classes[:a.classes]):
            if os.path.isdir(folder) and any(g.startswith(f"{c:04d}_") and g.endswith(".mat") for g in os.listdir(folder)):
                continue
            index, x = np.flatnonzero(y == c), []
            with torch.inference_mode():
                for i in range(0, len(index), a.batch):
                    x.append(f(torch.stack([ds[j][0] for j in index[i:i + a.batch]]).cuda()).float().cpu())
            save_class(folder, c, name, torch.cat(x).numpy(), index)
            n += len(index)
            print(f"{part} {c + 1}/{len(ds.classes)} {name}: {n / (time.time() - t):.0f} images/s", flush=True)


if __name__ == "__main__":
    main()
