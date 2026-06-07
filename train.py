"""
train.py
Main training script.

Usage:
    python train.py                        # GCN, default settings
    python train.py --arch GAT             # Graph Attention Network
    python train.py --arch MPNN            # Edge-aware MPNN
    python train.py --epochs 200 --lr 5e-4
    python train.py --arch GCN --hidden 256 --layers 4
"""

import argparse
import sys
import os

# ── make sure project root is on path (works on Windows too) ─────────────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich import box

console = Console()


def parse_args():
    p = argparse.ArgumentParser(
        description="GCN Molecular Solubility Prediction — ESOL Dataset"
    )
    p.add_argument("--arch",        default="GCN",  choices=["GCN","GAT","MPNN"],
                   help="Model architecture (default: GCN)")
    p.add_argument("--epochs",      type=int,   default=150)
    p.add_argument("--batch_size",  type=int,   default=32)
    p.add_argument("--lr",          type=float, default=1e-3)
    p.add_argument("--hidden",      type=int,   default=128,
                   help="Hidden channels per GCN layer")
    p.add_argument("--layers",      type=int,   default=3,
                   help="Number of GCN/GAT/MPNN layers")
    p.add_argument("--dropout",     type=float, default=0.2)
    p.add_argument("--patience",    type=int,   default=30,
                   help="Early-stopping patience (epochs)")
    p.add_argument("--seed",        type=int,   default=42)
    p.add_argument("--data_root",   default="data/esol")
    p.add_argument("--save_dir",    default="checkpoints")
    p.add_argument("--no_plot",     action="store_true",
                   help="Skip generating plots after training")
    return p.parse_args()


def banner(args):
    t = Table(box=box.SIMPLE, show_header=False, padding=(0, 2))
    t.add_column("key",   style="dim white",  width=20)
    t.add_column("value", style="bold cyan",  width=20)
    rows = [
        ("Architecture",   args.arch),
        ("Epochs",         str(args.epochs)),
        ("Batch size",     str(args.batch_size)),
        ("Learning rate",  str(args.lr)),
        ("Hidden dim",     str(args.hidden)),
        ("GNN layers",     str(args.layers)),
        ("Dropout",        str(args.dropout)),
        ("Patience",       str(args.patience)),
        ("Seed",           str(args.seed)),
    ]
    for k, v in rows:
        t.add_row(k, v)

    console.print(Panel(
        t,
        title="[bold cyan]━━  Molecular GCN — Solubility Prediction  ━━[/bold cyan]",
        subtitle="[dim]ESOL / Delaney Dataset · PyTorch Geometric[/dim]",
        border_style="cyan",
        padding=(1, 2),
    ))


def main():
    args = parse_args()
    banner(args)

    import torch
    torch.manual_seed(args.seed)

    # ── dataset ───────────────────────────────────────────────────────────────
    console.rule("[cyan]Dataset[/cyan]")
    from dataset import get_esol_splits, NUM_ATOM_FEATURES, NUM_EDGE_FEATURES
    train_data, val_data, test_data = get_esol_splits(
        root=args.data_root, seed=args.seed
    )
    console.print(
        f"  Atom feature dim: [yellow]{NUM_ATOM_FEATURES}[/yellow]   "
        f"Edge feature dim: [yellow]{NUM_EDGE_FEATURES}[/yellow]"
    )

    # ── model ─────────────────────────────────────────────────────────────────
    console.rule("[cyan]Model[/cyan]")
    from gcn import build_model
    model = build_model(
        arch        = args.arch,
        in_channels = NUM_ATOM_FEATURES,
        edge_dim    = NUM_EDGE_FEATURES,
        hidden_channels = args.hidden,
        num_layers  = args.layers,
        dropout     = args.dropout,
    )
    n_params = sum(p.numel() for p in model.parameters())
    console.print(f"  Model: [bold cyan]{model.name}[/bold cyan]   Params: [yellow]{n_params:,}[/yellow]")

    # ── train ─────────────────────────────────────────────────────────────────
    from trainer import train
    model, results, history = train(
        model,
        train_data, val_data, test_data,
        epochs      = args.epochs,
        batch_size  = args.batch_size,
        lr          = args.lr,
        patience    = args.patience,
        save_dir    = args.save_dir,
        device_str  = "cpu",
    )

    # ── plots ─────────────────────────────────────────────────────────────────
    if not args.no_plot:
        console.rule("[cyan]Plots[/cyan]")
        try:
            from visualize import plot_training_curves, plot_prediction_scatter, plot_molecule_grid
            import json

            hist_path = os.path.join(args.save_dir, f"{model.name}_history.json")

            p1 = plot_training_curves(hist_path, "plots/training_curves.png")
            console.print(f"  [green]✓[/green] Training curves  →  {p1}")

            all_data = train_data + val_data + test_data  # type: ignore
            p2 = plot_prediction_scatter(model, all_data, "cpu", "plots/prediction_scatter.png")
            console.print(f"  [green]✓[/green] Scatter plot     →  {p2}")

            p3 = plot_molecule_grid(model, test_data, "cpu", 12, "plots/molecule_grid.png")
            if p3:
                console.print(f"  [green]✓[/green] Molecule grid   →  {p3}")

        except Exception as e:
            console.print(f"  [yellow]⚠ Plotting error: {e}[/yellow]")

    console.print()
    console.print(
        Panel(
            "  Run inference with:\n\n"
            "  [bold cyan]python predict.py[/bold cyan]"
            "  [dim]-- interactive SMILES predictor[/dim]\n\n"
            f"  [bold cyan]python predict.py --smiles \"CCO\"[/bold cyan]"
            "  [dim]-- one-shot CLI[/dim]\n\n"
            f"  [bold cyan]python predict.py --arch {args.arch}[/bold cyan]"
            "  [dim]-- load specific architecture[/dim]",
            title="[bold]Next Steps[/bold]",
            border_style="dim",
            padding=(1, 3),
        )
    )


if __name__ == "__main__":
    main()
