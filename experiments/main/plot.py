import argparse
import sys
import os
import warnings
import numpy as np
import torch
import torchvision
import torchvision.transforms as T
import umap as umap_lib
from sklearn.decomposition import PCA
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle
from matplotlib.colors import Normalize
from pathlib import Path

plt.rcParams.update(
    {
        "font.size": 15,
        "axes.linewidth": 0.8,
    }
)

CIFAR10_MEAN = (0.49139968, 0.48215841, 0.44653091)
CIFAR10_STD = (0.24703223, 0.24348513, 0.26158784)

DATASET = "cifar10"
DEVICE = "cpu"
CLIP_R = 0.97  # clip near-boundary points before UMAP, for numerical stability


REQUIRED_CFG_KEYS = [
    "hidden_size",
    "num_classes",
    "mlp_dim",
    "num_hidden_layers",
    "patch_size",
    "image_size",
    "num_attention_heads",
    "curvature",
]

CFG_DEFAULTS = {
    "num_channels": 3,
    "final_op": "cls",
    "use_weight_norm": False,
    "concat_mode": "direct",
    "compute_scores": "lorentz_inner",
    "reset_params": "lorentz_kaiming",
    "a_default": 0.1,
    "layernorm": True,
    "residual_weight_init": 0.0,
    "residual_delta_init": 2.0,
    "attn_mask": None,
    "patch_embed_type": "linear",
}


def extract_config(ckpt):
    cfg = ckpt["config"]
    missing = [k for k in REQUIRED_CFG_KEYS if k not in cfg]
    if missing:
        raise KeyError(f"Checkpoint config is missing required field(s): {missing}")

    merged = {**CFG_DEFAULTS, **cfg}
    return merged


def build_model(state, cfg):
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from vit_hyperbolic.lorentz import Lorentz
    from vit_hyperbolic.model import LorentzViT

    model_cfg = {
        **cfg,
        "manifold": Lorentz(cfg["curvature"]),
        "dropout_rate": 0.0,
        "attn_dropout_rate": 0.0,
        "stochastic_depth_rate": 0.0,
    }
    model = LorentzViT(model_cfg)
    missing, unexpected = model.load_state_dict(state, strict=False)
    if missing or unexpected:
        print(
            f"WARNING load_state_dict mismatch: missing={missing} unexpected={unexpected}"
        )
    model.eval()
    return model


def get_cifar10_loader(data_dir, batch_size=256):
    tf = T.Compose([T.ToTensor(), T.Normalize(CIFAR10_MEAN, CIFAR10_STD)])
    ds = torchvision.datasets.CIFAR10(
        data_dir, train=False, download=True, transform=tf
    )
    g = torch.Generator()
    g.manual_seed(42)
    return torch.utils.data.DataLoader(
        ds, batch_size=batch_size, shuffle=True, num_workers=4, generator=g
    )


@torch.no_grad()
def extract_reps(model, loader, device):
    reps, labels = [], []
    for images, y in loader:
        reps.append(model.encode(images.to(device)).cpu())
        labels.append(y)
    return torch.cat(reps), torch.cat(labels)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--data-dir", default="data/")
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt["model"]
    cfg = extract_config(ckpt)
    num_classes = cfg["num_classes"]

    print(
        f"Checkpoint: epoch={ckpt.get('epoch')}  acc={ckpt.get('acc')}  dataset={DATASET}"
    )

    model = build_model(state, cfg).to(DEVICE)

    print("Loading data...")
    loader = get_cifar10_loader(args.data_dir)

    print("Extracting representations (full test set)...")
    reps, labels = extract_reps(model, loader, DEVICE)

    # Poincare radius from Lorentz coordinates
    s_np = reps[:, 1:].numpy()
    r_actual = np.linalg.norm(s_np / (1.0 + reps[:, :1].numpy()), axis=1)
    print(
        f"Mean radius: {r_actual.mean():.4f}  Std: {r_actual.std():.4f}"
        f"  (min={r_actual.min():.4f}  max={r_actual.max():.4f})"
    )

    # Clip near-boundary points for numerical stability
    reps_np = reps.numpy().astype(np.float64)
    if r_actual.max() > CLIP_R:
        r2 = CLIP_R**2
        t_c = (1.0 + r2) / (1.0 - r2)
        s_c = (
            s_np
            / np.linalg.norm(s_np, axis=1, keepdims=True).clip(1e-9)
            * (2.0 * CLIP_R / (1.0 - r2))
        )
        mask = r_actual > CLIP_R
        reps_np[mask, 0] = t_c
        reps_np[mask, 1:] = s_c[mask].astype(np.float64)

    print("Pre-processing with PCA (50 components)...")
    pre = PCA(n_components=50, random_state=42).fit_transform(reps_np)

    print("Running UMAP (output_metric=hyperboloid)...")
    reducer = umap_lib.UMAP(
        n_components=2, output_metric="hyperboloid", n_jobs=1, random_state=42
    )
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning, module="umap")
        emb2d = reducer.fit_transform(pre).astype(np.float64)
    t_coord = np.sqrt(1.0 + np.sum(emb2d**2, axis=1, keepdims=True))
    poincare = emb2d / (1.0 + t_coord)

    # Select classes (all 10 for CIFAR-10)
    rng = np.random.default_rng(42)
    labs = labels.numpy()
    shown = sorted(rng.choice(num_classes, size=num_classes, replace=False).tolist())
    cmap = plt.cm.viridis
    color_norm = Normalize(vmin=0, vmax=len(shown) - 1)
    color_idx = {c: i for i, c in enumerate(shown)}

    def cc(c):
        return cmap(color_norm(color_idx[c]))

    fig, (ax, ax_r) = plt.subplots(1, 2, figsize=(10, 5))

    def add_colorbars():
        fig.tight_layout(w_pad=3.5)
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        fig_bb = fig.get_window_extent(renderer)
        for target_ax in (ax, ax_r):
            ax_bb = target_ax.get_window_extent(renderer)
            x0 = (ax_bb.x1 - fig_bb.x0) / fig_bb.width + 0.008
            y0 = (ax_bb.y0 - fig_bb.y0) / fig_bb.height
            h = ax_bb.height / fig_bb.height
            cax = fig.add_axes([x0, y0, 0.015, h])
            sm = plt.cm.ScalarMappable(cmap=cmap, norm=color_norm)
            sm.set_array([])
            cbar = fig.colorbar(sm, cax=cax)
            cbar.ax.yaxis.set_tick_params(length=2, labelsize=9)
            cbar.set_ticks(range(len(shown)))
            cbar.set_ticklabels([str(c) for c in shown])

    # Poincare disk
    ax.set_title("Poincaré Ball", fontsize=plt.rcParams["font.size"])
    ax.add_patch(
        Circle((0, 0), 1.0, fill=False, edgecolor="black", linewidth=1.0, zorder=10)
    )
    for c in shown:
        idx = np.where(labs == c)[0]
        ax.scatter(
            poincare[idx, 0],
            poincare[idx, 1],
            s=6,
            alpha=0.75,
            color=cc(c),
            linewidths=0,
            zorder=5,
        )
    ax.set_xlim(-1.0, 1.0)
    ax.set_ylim(-1.0, 1.0)
    ax.set_aspect("equal")
    ax.set_xticks([-1, 0, 1])
    ax.set_yticks([-1, 0, 1])
    ax.set_xlabel("$z_0$")
    ax.set_ylabel("$z_1$")
    ax.tick_params(direction="in", length=3)
    for spine in ax.spines.values():
        spine.set_visible(True)

    # Radius histogram (true Lorentz-derived radius, not UMAP's output radius)
    ax_r.set_title("Radius Distribution", fontsize=plt.rcParams["font.size"])
    for c in shown:
        idx = np.where(labs == c)[0]
        ax_r.hist(
            r_actual[idx],
            bins=20,
            density=True,
            histtype="step",
            color=cc(c),
            linewidth=0.8,
        )
    ax_r.set_xlim(0.5, 1.0)
    ax_r.set_xlabel("Poincaré radius $r$")
    ax_r.set_box_aspect(1)
    ax_r.tick_params(direction="in", length=3)

    add_colorbars()

    plots_dir = Path("plotting/plots")
    plots_dir.mkdir(parents=True, exist_ok=True)
    out = args.output or str(plots_dir / f"poincare_{DATASET}.pdf")
    fig.savefig(out, bbox_inches="tight")
    print(f"Saved → {out}")


if __name__ == "__main__":
    main()
