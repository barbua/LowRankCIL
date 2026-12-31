# Low-Rank Generative Classifiers for Exemplar-Free Class-Incremental Learning

Code for the paper *Low-Rank Generative Classifiers for Exemplar-Free Class-Incremental Learning* by Rittwika Kansabanik and
Adrian Barbu.

Every class gets its own low-rank Gaussian model of the features of a pre-trained network (PPCA or LFA). An image is assigned
to the class with the smallest regularized Mahalanobis distance. Adding a class needs only the images of that class: nothing
is stored from the earlier classes except their models, and these do not change.

## Use the classifier

```python
from lowrank_cil import LowRankClassifier

model = LowRankClassifier(rank=20)          # model="lfa" for a separate noise variance for every feature
model.add_classes(X0, y0)                   # features (n x d) and labels of the first task
model.add_classes(X1, y1)                   # later: new classes only
labels = model.predict(X)
```

`python tests/test_classifier.py` checks the installation in a few seconds, without data or a GPU.

## Install

```
pip install -r requirements.txt             # after installing torch for your CUDA version
```

Run all commands from this folder. The experiments need a GPU with 16 GB of memory.

## See the results without running anything

`results/` holds the results behind the paper, for every class order.

```
python make_tables.py                       # Tables I-VI, S1 and S3
python make_figures.py                      # Figure 1 and Figures S1-S3, written to figures/
python experiments/choose_constants_cifar10.py summary       # Table S2
```

## Reproduce the results

### 1. Network weights and data

CIFAR-10 and CIFAR-100 are downloaded automatically to `data/`. Put the network weights in `weights/`:

| File | Source |
|---|---|
| `dinov3_vitl16.pth` | `dinov3_vitl16_pretrain_lvd1689m` from [Meta](https://github.com/facebookresearch/dinov3) (access on request, own license) |
| `vitb16.safetensors` | `model.safetensors` of [timm/vit_base_patch16_224.augreg_in21k_ft_in1k](https://huggingface.co/timm/vit_base_patch16_224.augreg_in21k_ft_in1k) |
| `RN50x4.pt` | CLIP RN50x4 from [OpenAI](https://github.com/openai/CLIP) (the address is in `clip/clip.py` there) |

ImageNet-1k is needed as two folders, `train/` and `val/`, with one folder for each class in both.

### 2. Features

```
python extract/dinov3.py --model weights/dinov3_vitl16.pth --dataset cifar10  --out features/cifar10_dinov3
python extract/dinov3.py --model weights/dinov3_vitl16.pth --dataset cifar100 --out features/cifar100_dinov3
python extract/vitb16.py --weights weights/vitb16.safetensors --out features/cifar100_vitb16
python extract/clip_rn50x4.py --weights weights/RN50x4.pt --dataset cifar100 --out features/cifar100_clip
python extract/clip_rn50x4.py --weights weights/RN50x4.pt --dataset imagefolder --data IMAGENET --out features/imagenet_clip
python extract/dinov3.py --model weights/dinov3_vitl16.pth --dataset imagefolder --data IMAGENET --out features/imagenet_dinov3
python experiments/adapt_first_task.py --weights weights/vitb16.safetensors --out features/adapted
```

The features are saved as one `.mat` file for each class (`feature`: images x dimensions), so features from other networks can
be used in the same way.

### 3. Class-incremental learning (Tables I, II, III, VI and S3)

```
python experiments/class_incremental.py --features features/cifar100_dinov3 --orders 20 --lfa --select --out results/fixed/cifar100_dinov3.csv
python experiments/class_incremental.py --features features/cifar100_vitb16 --orders 20 --lfa --select --out results/fixed/cifar100_vitb16.csv
python experiments/class_incremental.py --features features/cifar100_clip   --orders 5  --lfa          --out results/fixed/cifar100_clip.csv
python experiments/class_incremental.py --features features/imagenet_clip   --orders 5                 --out results/fixed/imagenet_clip.csv
python experiments/class_incremental.py --adapted  features/adapted                                    --out results/fixed/cifar100_vitb16_adapted.csv
```

Repeat the five commands with `--constants held-out` instead of `--lfa --select`, and write to `results/held_out/`. These runs
choose the regularization constants on held-out images of the first task. The tables report the shared covariance, ridge
regression and FeCAM with the better of the two procedures.

### 4. The regularization constants (Table S2)

```
python experiments/choose_constants_cifar10.py rules  --weights weights/vitb16.safetensors
python experiments/choose_constants_cifar10.py others --weights weights/vitb16.safetensors
```

### 5. Feature selection (Tables IV and V, Figure 1)

```
python experiments/feature_selection.py --features features/cifar10_dinov3  --seeds 0 1 2 --out results/selection/cifar10.csv
python experiments/feature_selection.py --features features/cifar100_dinov3 --seeds 0 1 2 --out results/selection/cifar100.csv
python experiments/feature_selection.py --features features/imagenet_dinov3 --seeds 0     --out results/selection/imagenet.csv
python experiments/simple_rankings.py   --features features/cifar10_dinov3  --out results/selection/simple_cifar10.csv
python experiments/simple_rankings.py   --features features/cifar100_dinov3 --out results/selection/simple_cifar100.csv
python experiments/simple_rankings.py   --features features/imagenet_dinov3 --random 1 --out results/selection/simple_imagenet.csv
python experiments/random_subset.py     --features features/cifar100_dinov3 --out results/selection/random_subset_cifar100.csv
```

### 6. Simulations (Table S1, Figures S1-S3), and the eigenvalues in Section VII-C

```
python experiments/simulations.py all --out results/simulations
python experiments/class_eigenvalues.py features/cifar100_dinov3/Train features/cifar100_vitb16/Train features/cifar100_clip/Train features/imagenet_clip/Train
```

## Running times and agreement with the paper

On an RTX 5080 Laptop GPU, each command of step 3 takes 1 to 7 minutes for CIFAR-100, the simulations 13 minutes, the adapters
about 5 minutes for each class order with 10 tasks, and step 4 about 45 minutes. Feature selection takes about 10 minutes for CIFAR-100
and several hours for ImageNet-1k.

The class-incremental results on CIFAR-100 and ImageNet-1k, the simulations, Table IV for CIFAR-10 and CIFAR-100, Table IV
for PPCA on ImageNet-1k, and Table V were recomputed with this code. They agree with the paper, up to 0.01 in the last digit of
a few cells. The other methods of Table IV on ImageNet-1k (`results/selection/imagenet.csv`) and the full comparison behind
Table S2, with 10 repetitions, were computed with earlier versions of the same scripts and converted to the present format.
Training on a GPU is not exactly repeatable: a new run of the adapters gave 90.81% instead of 90.78%.

## Files

| | |
|---|---|
| `lowrank_cil/classifier.py` | the classifier, for use in other projects |
| `lowrank_cil/models.py` | class statistics, LFA, and the classifiers that are compared (low-rank, full covariance, FeCAM, shared covariance, ridge) |
| `lowrank_cil/protocols.py` | class orders and the two incremental protocols |
| `lowrank_cil/ranking.py`, `fsa_tisp.py` | SNR rankings (PPCA, LFA, ELF, HeteroPCA), FSA and TISP |
| `lowrank_cil/vit.py` | ViT-B/16 with adapters trained on the first task |
| `lowrank_cil/simulation.py` | simulated data and the estimators for many data sets at once |
| `lowrank_cil/features.py` | reading and writing features |
| `extract/`, `experiments/` | one script for each step above; every script explains itself with `--help` |
| `results/` | the results of the paper as CSV files |

## Notes

- FeCAM is our implementation of Eqs. (7)-(10) of Goswami et al. (NeurIPS 2023), not the authors' code.
- Class order `-1` in the result files is NumPy's permutation with seed 1993, the order of the published results in Table II.
- The published results of other methods in Tables I and II are quoted in the paper and are not part of this repository.
- `lowrank_cil/clip_model.py` is copied from [OpenAI's CLIP](https://github.com/openai/CLIP) under its MIT license.

## Citation

```bibtex
@unpublished{kansabanik2026lowrank,
  title  = {Low-Rank Generative Classifiers for Exemplar-Free Class-Incremental Learning},
  author = {Kansabanik, Rittwika and Barbu, Adrian},
  note   = {Submitted},
  year   = {2026}
}
```
