"""
utils/visualize.py
Produces publication-quality plots:
  • Training curves (RMSE/R² vs epoch)
  • Predicted vs actual scatter with error distribution
  • Molecule grid with predicted solubility
  • Feature importance heatmap (atom-level gradient attribution)
"""

import json
import os
import math

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import FancyBboxPatch
import torch
from torch_geometric.loader import DataLoader

# ── Palette ───────────────────────────────────────────────────────────────────
BG      = "#0d1117"
PANEL   = "#161b22"
ACCENT  = "#58a6ff"
GREEN   = "#3fb950"
ORANGE  = "#e3b341"
RED     = "#f85149"
PURPLE  = "#bc8cff"
GRID    = "#21262d"
TEXT    = "#e6edf3"
TEXT_DIM= "#8b949e"

CMAP_DIV = LinearSegmentedColormap.from_list(
    "mol", ["#f85149", "#e3b341", "#3fb950"], N=256
)

matplotlib.rcParams.update({
    "figure.facecolor":  BG,
    "axes.facecolor":    PANEL,
    "axes.edgecolor":    GRID,
    "axes.labelcolor":   TEXT,
    "xtick.color":       TEXT_DIM,
    "ytick.color":       TEXT_DIM,
    "text.color":        TEXT,
    "grid.color":        GRID,
    "grid.linestyle":    "--",
    "grid.alpha":        0.5,
    "font.family":       "monospace",
    "font.size":         11,
    "axes.titlesize":    13,
    "axes.titleweight":  "bold",
})


# ── 1. Training curves ────────────────────────────────────────────────────────
def plot_training_curves(history_path: str, out_path: str = "plots/training_curves.png"):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with open(history_path) as f:
        data = json.load(f)
    h = data["history"]
    r = data["results"]

    epochs      = [x["epoch"]      for x in h]
    train_rmse  = [x["train_rmse"] for x in h]
    val_rmse    = [x["val_rmse"]   for x in h]
    val_r2      = [x["val_r2"]     for x in h]
    lr_vals     = [x["lr"]         for x in h]

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(
        f"  {r['model']}  ·  ESOL Solubility Prediction",
        fontsize=16, fontweight="bold", color=TEXT, x=0.05, ha="left"
    )
    fig.patch.set_facecolor(BG)

    # RMSE
    ax = axes[0]
    ax.plot(epochs, train_rmse, color=ORANGE, lw=2, label="Train RMSE", alpha=0.9)
    ax.plot(epochs, val_rmse,   color=ACCENT,  lw=2, label="Val RMSE",   alpha=0.9)
    best_e = epochs[int(np.argmin(val_rmse))]
    best_v = min(val_rmse)
    ax.axvline(best_e, color=GREEN, lw=1, ls="--", alpha=0.7)
    ax.annotate(f"best {best_v:.3f}", xy=(best_e, best_v),
                xytext=(best_e + len(epochs)*0.05, best_v + 0.05),
                color=GREEN, fontsize=9, arrowprops=dict(arrowstyle="->", color=GREEN))
    ax.set_title("RMSE vs Epoch")
    ax.set_xlabel("Epoch"); ax.set_ylabel("RMSE (log mol/L)")
    ax.legend(framealpha=0.15, labelcolor=TEXT)
    ax.grid(True)

    # R²
    ax = axes[1]
    ax.plot(epochs, val_r2, color=PURPLE, lw=2, alpha=0.9)
    ax.axhline(1.0, color=GRID, lw=1, ls=":")
    ax.fill_between(epochs, val_r2, alpha=0.1, color=PURPLE)
    ax.set_title("Validation R² vs Epoch")
    ax.set_xlabel("Epoch"); ax.set_ylabel("R²")
    ax.set_ylim(max(min(val_r2) - 0.05, -0.1), 1.05)
    ax.grid(True)

    # LR schedule
    ax = axes[2]
    ax.plot(epochs, lr_vals, color=RED, lw=2, alpha=0.9)
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR")
    ax.set_yscale("log")
    ax.grid(True)

    # metrics box
    fig.text(
        0.82, 0.92,
        f"Test RMSE: {r['test_rmse']:.4f}   "
        f"Test MAE: {r['test_mae']:.4f}   "
        f"Test R²: {r['test_r2']:.4f}",
        fontsize=10, color=GREEN, ha="right",
        bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.3"),
    )

    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


# ── 2. Prediction scatter ─────────────────────────────────────────────────────
def plot_prediction_scatter(
    model, dataset, device_str: str = "cpu",
    out_path: str = "plots/prediction_scatter.png"
):
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    device = torch.device(device_str)
    model.eval().to(device)

    loader = DataLoader(dataset, batch_size=64)
    preds, trues = [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            kw = dict(x=batch.x, edge_index=batch.edge_index, batch=batch.batch)
            if hasattr(batch, "edge_attr") and batch.edge_attr is not None:
                kw["edge_attr"] = batch.edge_attr
            p = model(**kw).squeeze(-1).cpu().numpy()
            t = batch.y.squeeze(-1).cpu().numpy()
            preds.extend(p); trues.extend(t)

    preds = np.array(preds); trues = np.array(trues)
    errors = preds - trues

    fig = plt.figure(figsize=(14, 6))
    fig.patch.set_facecolor(BG)
    gs = gridspec.GridSpec(1, 2, figure=fig, wspace=0.35)

    # — scatter —
    ax1 = fig.add_subplot(gs[0])
    sc = ax1.scatter(trues, preds, c=np.abs(errors), cmap=CMAP_DIV,
                     s=25, alpha=0.75, linewidths=0.3, edgecolors="none")
    lims = [min(trues.min(), preds.min()) - 0.3,
            max(trues.max(), preds.max()) + 0.3]
    ax1.plot(lims, lims, color=GRID, lw=1.5, ls="--", label="y = x")
    cb = fig.colorbar(sc, ax=ax1, pad=0.02)
    cb.set_label("|Error|", color=TEXT_DIM, fontsize=9)
    cb.ax.yaxis.set_tick_params(color=TEXT_DIM)
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT_DIM)

    r2_val = 1 - np.sum((trues - preds)**2) / np.sum((trues - trues.mean())**2)
    rmse_v = math.sqrt(((preds - trues)**2).mean())
    ax1.set_title("Predicted vs Actual Solubility")
    ax1.set_xlabel("Actual  (log mol/L)"); ax1.set_ylabel("Predicted  (log mol/L)")
    ax1.set_xlim(lims); ax1.set_ylim(lims)
    ax1.legend(framealpha=0.15, labelcolor=TEXT)
    ax1.text(0.05, 0.93, f"RMSE={rmse_v:.3f}   R²={r2_val:.3f}",
             transform=ax1.transAxes, color=GREEN, fontsize=10,
             bbox=dict(facecolor=PANEL, edgecolor=GRID, boxstyle="round,pad=0.25"))
    ax1.grid(True)

    # — error distribution —
    ax2 = fig.add_subplot(gs[1])
    n, bins, patches = ax2.hist(errors, bins=40, edgecolor=BG, linewidth=0.5)
    for patch, val in zip(patches, (bins[:-1] + bins[1:]) / 2):
        frac = (val - bins[0]) / (bins[-1] - bins[0] + 1e-9)
        patch.set_facecolor(CMAP_DIV(frac))
    ax2.axvline(0, color=ACCENT, lw=1.5, ls="--")
    ax2.axvline(errors.mean(), color=ORANGE, lw=1.5, ls="--",
                label=f"μ={errors.mean():.3f}")
    ax2.set_title("Residual Distribution")
    ax2.set_xlabel("Prediction Error  (log mol/L)")
    ax2.set_ylabel("Count")
    ax2.legend(framealpha=0.15, labelcolor=TEXT)
    ax2.grid(True)

    plt.suptitle("  Model Evaluation — ESOL Dataset", fontsize=14,
                 fontweight="bold", color=TEXT, x=0.02, ha="left")
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
    return out_path


# ── 3. Molecule grid ──────────────────────────────────────────────────────────
def plot_molecule_grid(
    model, dataset, device_str: str = "cpu", n: int = 12,
    out_path: str = "plots/molecule_grid.png"
):
    """Draw molecules coloured by predicted solubility."""
    try:
        from rdkit import Chem
        from rdkit.Chem import Draw
        from rdkit.Chem.Draw import rdMolDraw2D
        from PIL import Image
        import io
    except ImportError:
        print("rdkit / Pillow not available — skipping molecule grid.")
        return None

    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    device = torch.device(device_str)
    model.eval().to(device)

    indices = np.random.choice(len(dataset), min(n, len(dataset)), replace=False)
    mols, labels, actual, predicted = [], [], [], []

    loader = DataLoader([dataset[int(i)] for i in indices], batch_size=len(indices))
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            kw = dict(x=batch.x, edge_index=batch.edge_index, batch=batch.batch)
            if hasattr(batch, "edge_attr") and batch.edge_attr is not None:
                kw["edge_attr"] = batch.edge_attr
            preds = model(**kw).squeeze(-1).cpu().numpy()

    for idx, pred in zip(indices, preds):
        smi = dataset[int(idx)].smiles
        mol = Chem.MolFromSmiles(smi)
        if mol:
            mols.append(mol)
            true_val = dataset[int(idx)].y.item()
            predicted.append(pred)
            actual.append(true_val)
            labels.append(f"pred={pred:.2f}\ntrue={true_val:.2f}")

    cols = 4
    rows = math.ceil(len(mols) / cols)
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4, rows * 3.5))
    fig.patch.set_facecolor(BG)
    axes = np.array(axes).flatten()

    norm = plt.Normalize(min(predicted), max(predicted))
    sm   = plt.cm.ScalarMappable(cmap=CMAP_DIV, norm=norm)

    for ax, mol, pred, true_v, label in zip(axes, mols, predicted, actual, labels):
        drawer = rdMolDraw2D.MolDraw2DSVG(300, 250)
        drawer.drawOptions().addStereoAnnotation = True
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg  = drawer.GetDrawingText()
        img  = Draw.MolToImage(mol, size=(300, 250))

        ax.imshow(np.array(img))
        color = CMAP_DIV(norm(pred))
        for spine in ax.spines.values():
            spine.set_edgecolor(color); spine.set_linewidth(3)
        ax.set_title(label, fontsize=9, color=TEXT, pad=4)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_facecolor(PANEL)

    for ax in axes[len(mols):]:
        ax.set_visible(False)

    cb_ax = fig.add_axes([0.92, 0.1, 0.015, 0.8])
    fig.colorbar(sm, cax=cb_ax, label="Predicted log-solubility")
    cb_ax.yaxis.label.set_color(TEXT)
    cb_ax.tick_params(colors=TEXT_DIM)

    fig.suptitle("  Molecule Grid — Predicted Solubility", fontsize=14,
                 fontweight="bold", color=TEXT, x=0.02, ha="left")
    plt.savefig(out_path, dpi=120, bbox_inches="tight")
    plt.close()
    return out_path
