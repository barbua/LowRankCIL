"""ViT-B/16 with adapters that are trained on the first task only, and its features."""
import time

import numpy as np
import torch
import torch.nn.functional as F
import torchvision

MODEL = "vit_base_patch16_224.augreg_in21k_ft_in1k"


def load_weights(path):
    if path.endswith(".safetensors"):
        from safetensors.torch import load_file
        sd = load_file(path)
    else:
        sd = torch.load(path, map_location="cpu", weights_only=True)
    return {k: v for k, v in sd.items() if not k.startswith(("head", "pre_logits"))}


def cifar(name, root, train, device="cuda"):
    """Images (uint8) and labels, class by class, in the same order as the saved features."""
    ds = getattr(torchvision.datasets, name)(root, train=train, download=True)
    y = np.array(ds.targets)
    i = np.argsort(y, kind="stable")
    return torch.from_numpy(ds.data[i]).permute(0, 3, 1, 2).to(device), torch.from_numpy(y[i]).to(device)


class AdaptedViT(torch.nn.Module):
    """The pre-trained network stays fixed. Each block has a bottleneck adapter with 64 units in parallel to its MLP,
    scaled by 0.1 and initialized so that it does not change the network."""

    def __init__(self, weights):
        super().__init__()
        import timm
        self.v = timm.create_model(MODEL, pretrained=False, num_classes=0)
        self.v.load_state_dict(load_weights(weights))
        self.v.requires_grad_(False)
        self.down = torch.nn.ModuleList(torch.nn.Linear(768, 64) for _ in self.v.blocks)
        self.up = torch.nn.ModuleList(torch.nn.Linear(64, 768) for _ in self.v.blocks)
        for a, b in zip(self.down, self.up):
            torch.nn.init.kaiming_uniform_(a.weight, a=5 ** 0.5)
            for p in (a.bias, b.weight, b.bias):
                torch.nn.init.zeros_(p)

    def forward(self, x, adapters=True):
        v = self.v
        x = v.norm_pre(v.patch_drop(v._pos_embed(v.patch_embed(x))))
        for b, down, up in zip(v.blocks, self.down, self.up):
            x = x + b.attn(b.norm1(x))
            z = x + b.mlp(b.norm2(x))
            x = z + 0.1 * up(F.relu(down(x))) if adapters else z
        return v.norm(x)[:, 0]


def center_crop(images):
    """Resize to 256, crop 224, values in [0, 1]."""
    x = F.interpolate(images.float(), size=256, mode="bicubic", antialias=True, align_corners=False).round().clamp(0, 255)
    return x[:, :, 16:240, 16:240] / 255


def random_crops(images):
    """Random resized crops (5-100% of the area) and horizontal flips."""
    n, dev = len(images), images.device
    area = torch.empty(n, device=dev).uniform_(0.05, 1.0)
    ratio = torch.exp(torch.empty(n, device=dev).uniform_(np.log(3 / 4), np.log(4 / 3)))
    w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1)
    cx, cy = (torch.rand(n, device=dev) * 2 - 1) * (1 - w), (torch.rand(n, device=dev) * 2 - 1) * (1 - h)
    flip = (torch.rand(n, device=dev) < 0.5).float() * 2 - 1
    o = torch.zeros(n, device=dev)
    T = torch.stack([torch.stack([w * flip, o, cx], 1), torch.stack([o, h, cy], 1)], 1)
    grid = F.affine_grid(T, (n, 3, 224, 224), align_corners=False)
    return F.grid_sample(images.float() / 255, grid, mode="bicubic", padding_mode="border", align_corners=False).clamp(0, 1)


@torch.no_grad()
def extract(net, images, adapters, batch=250):
    net.eval()
    out = []
    for i in range(0, len(images), batch):
        with torch.autocast("cuda", dtype=torch.float16):
            out.append(net(center_crop(images[i:i + batch]), adapters).float().clone())
    return torch.cat(out)


def adapt(weights, images, labels, first, use, seed, epochs=20, batch=48, lr=0.05, weight_decay=5e-4):
    """Train the adapters on the images of the classes `first` selected by the mask `use`, with a cosine classifier that
    is discarded afterwards. The settings were fixed in advance and not tuned."""
    dev, t = images.device, time.time()
    torch.manual_seed(seed)
    net = AdaptedViT(weights).to(dev)
    index = torch.nonzero(torch.isin(labels, first) & use)[:, 0]
    target = torch.full((int(labels.max()) + 1,), -1, device=dev)
    target[first] = torch.arange(len(first), device=dev)
    W = torch.nn.Parameter(torch.randn(len(first), 768, device=dev) * 0.02)
    scale = torch.nn.Parameter(torch.tensor(16.0, device=dev))
    opt = torch.optim.SGD([*net.down.parameters(), *net.up.parameters(), W, scale], lr=lr, momentum=0.9, weight_decay=weight_decay)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    net.eval()                                                                   # this model has no dropout
    for e in range(epochs):
        p, total, hits = index[torch.randperm(len(index), device=dev)], 0.0, 0
        for i in range(0, len(p), batch):
            j = p[i:i + batch]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(random_crops(images[j]))
            out = scale * F.normalize(z.float()) @ F.normalize(W).T
            loss = F.cross_entropy(out, target[labels[j]])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total, hits = total + float(loss.detach()) * len(j), hits + int((out.argmax(1) == target[labels[j]]).sum())
        schedule.step()
        if e in (0, epochs // 2, epochs - 1):
            print(f"  epoch {e + 1}: loss {total / len(p):.3f}, training accuracy {100 * hits / len(p):.1f}, {time.time() - t:.0f} s", flush=True)
    return net
