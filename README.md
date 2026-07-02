# LoViT: Intrinsic Lorentz Vision Transformer

Fully hyperbolic architectures, built predominantly on the Lorentz model, have become a powerful way to represent the latent hierarchies in visual data. Yet many of their core operations, such as the linear layer, are extrinsic: they apply Euclidean operations in the ambient space and re-project onto the manifold. This is a shortcut which has recently shown to nullify the main potential of using hyperbolic geometry for representation learning. Building on recently developed intrinsic formulations in the Lorentz model, this work introduces LoViT, the first Intrinsic Lorentz Vision Transformer. Our proposed vision transformer extends intrinsic treatment towards attention and classification, with a residual connection defined as geodesic interpolation that we prove is the exact weighted Fréchet mean for any learned weight ratio. Trained from scratch under a single controlled pipeline, LoViT attains strong top-1 accuracy on CIFAR-10, CIFAR-100, and Tiny-ImageNet, surpassing a Euclidean baseline and extrinsic hyperbolic transformers, with errors falling closer to the true class in the label hierarchy.

## Repository structure

```
config_base.py            Shared Config dataclass (training/arch hyperparameters + dataset presets)
environment.yml           Conda environment
run.sh                    Convenience script to launch a training run

vit/                      Euclidean ViT baseline
vit_hyperbolic/           LoViT — intrinsic Lorentz ViT (this paper)
vit_hypercore/            Extrinsic hyperbolic ViT baseline (HyperCore-style ops)
vit_hexformer/            Extrinsic hyperbolic ViT baseline (Lorentz encoder + Lorentz decoder)

experiments/main/         Training entry point + data loading utilities
experiments/hyperbolic/   Hierarchical (WordNet / superclass) evaluation
```

Each model directory ships its own `config.yml` with the hyperparameters used for that
architecture (learning rate, curvature, regularization, ...); `train.py` loads it as the
default set of CLI arguments, so any flag can still be overridden from the command line.

## Models

| `--model` flag | Directory          | Description                                                                 |
|-----------------|--------------------|-------------------------------------------------------------------------------|
| `euclidean`     | `vit/`             | Standard Euclidean ViT baseline                                              |
| `hyperbolic`    | `vit_hyperbolic/`  | **LoViT** — intrinsic Lorentz ViT with geodesic-interpolation residuals      |
| `hypercore`     | `vit_hypercore/`   | Extrinsic hyperbolic ViT baseline                                             |
| `hexformer`     | `vit_hexformer/`   | Extrinsic hyperbolic ViT baseline (Lorentz encoder + Lorentz decoder)         |

## Setup

```bash
conda env create -f environment.yml
conda activate hvit
```

## Datasets

Experiments use CIFAR-10, CIFAR-100, and Tiny-ImageNet. All three are downloaded
automatically on first run into `data/` (Tiny-ImageNet is fetched and unzipped from the
official Stanford CS231n mirror). No manual download step is required.

| `--dataset`      | Image size | Classes |
|-------------------|-----------:|--------:|
| `cifar10`         | 32×32      | 10      |
| `cifar100`        | 32×32      | 100     |
| `tiny_imagenet`   | 64×64      | 200     |

## Training

`run.sh` is a thin wrapper around `experiments/main/train.py` that fills in an
architecture-size preset (tiny/small/base) on top of the per-model `config.yml` defaults:

```bash
./run.sh <model> <size>
# e.g.
./run.sh hyperbolic base     # LoViT, base size
./run.sh euclidean tiny      # Euclidean baseline, tiny size
```

Edit the `EPOCHS`, `BATCH_SIZE`, `DATASET`, and `AUGMENTATION` variables at the top of
`run.sh` to change the run; it was originally written as a Slurm job script and has since
been generalized to run on any machine with a GPU (or CPU).

For finer control, call `train.py` directly — any field of `Config` (in `config_base.py`)
can be passed as a flag:

```bash
python experiments/main/train.py \
  --model hyperbolic \
  --dataset cifar100 \
  --epochs 300 \
  --batch_size 128 \
  --patch_size 4 \
  --curvature 1.0 \
  --num_hidden_layers 12 --hidden_size 768 --num_attention_heads 12 --mlp_dim 3072 \
  --checkpoint_dir checkpoints/cifar100/hyperbolic_base
```

Run `python experiments/main/train.py --model <model> --help` to see the full set of
available flags for a given model (it changes slightly per model — e.g. `hypercore` and
`hexformer` expose extra Riemannian-optimizer knobs).

Checkpoints are saved to `--checkpoint_dir` whenever validation accuracy improves, and
include the model weights, optimizer/scheduler state, and the resolved `Config` (so a
checkpoint is self-describing and can be reloaded without knowing the original CLI flags).

## Hierarchical evaluation

`experiments/hyperbolic/eval_hierarchy.py` measures how "close" wrong predictions are in
the underlying class hierarchy (CIFAR-100 superclasses, or a WordNet-derived tree for
Tiny-ImageNet), following the hierarchical classification metrics of
Kosmopoulos et al. (2015) and the Tree-Induced Error of Dekel et al. (2004): Top-1
accuracy, TIE, LCA height, Jaccard similarity, hierarchical precision, and hierarchical
recall.

```bash
python experiments/hyperbolic/eval_hierarchy.py --dataset cifar100
python experiments/hyperbolic/eval_hierarchy.py --dataset tiny_imagenet
```

This script expects one trained checkpoint per model under `checkpoints_final/...` (see
the `CHECKPOINTS` dict at the top of the file for the exact paths); models without a
checkpoint present are skipped automatically. The checkpoints used for the paper's
results will be released on Hugging Face — instructions for downloading and placing them
will be added here later.
