"""
benchmark.py
Train all three architectures (GCN, GAT, MPNN) and print a comparison table.

Usage:
    python benchmark.py
    python benchmark.py --epochs 100 --quick
"""

import argparse
import sys
import os
import json
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.rule import Rule
from rich import box

console = Console()


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs",     type=int,   default=150)
    p.add_argument("--hidden",     type=int,   default=128)
    p.add_argument("--layers",     type=int,   default=3)
    p.add_argument("--batch_size", type=int,   default=32)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--patience",   type=int,   default=30)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--quick",      action="store_true",
                   help="50 epochs, smaller model — for quick testing")
    return p.parse_args()


def main():
    args = parse_args()
    if args.quick:
        args.epochs, args.hidden, args.layers, args.patience = 50, 64, 2, 15

    console.print(Panel(
        "[bold cyan]Architecture Benchmark[/bold cyan]\n"
        "[dim]GCN vs GAT vs MPNN — ESOL Solubility Dataset[/dim]",
        border_style="cyan",
        padding=(0, 4),
    ))

    torch.manual_seed(args.seed)

    from dataset import get_esol_splits, NUM_ATOM_FEATURES, NUM_EDGE_FEATURES
    from gcn import build_model
    from trainer import train

    train_data, val_data, test_data = get_esol_splits(seed=args.seed)

    archs   = ["GCN", "GAT", "MPNN"]
    all_res = []

    for arch in archs:
        console.rule(f"[bold cyan]{arch}[/bold cyan]")
        model = build_model(
            arch            = arch,
            in_channels     = NUM_ATOM_FEATURES,
            edge_dim        = NUM_EDGE_FEATURES,
            hidden_channels = args.hidden,
            num_layers      = args.layers,
        )
        t0 = time.time()
        _, results, _ = train(
            model, train_data, val_data, test_data,
            epochs     = args.epochs,
            batch_size = args.batch_size,
            lr         = args.lr,
            patience   = args.patience,
            save_dir   = "checkpoints",
            device_str = "cpu",
        )
        results["wall_time"] = time.time() - t0
        results["params"]    = sum(p.numel() for p in model.parameters())
        all_res.append(results)

    # ── Summary table ─────────────────────────────────────────────────────────
    console.print()
    console.rule("[bold cyan]  Benchmark Summary  [/bold cyan]")
    t = Table(
        box=box.MINIMAL_HEAVY_HEAD,
        header_style="bold magenta",
        show_lines=True,
        expand=True,
    )
    t.add_column("Architecture", style="bold cyan",  width=14)
    t.add_column("Params",       style="white",      width=10)
    t.add_column("Test RMSE ↓",  style="green",      width=12)
    t.add_column("Test MAE ↓",   style="blue",       width=12)
    t.add_column("Test R² ↑",    style="magenta",    width=12)
    t.add_column("Wall time",    style="dim",        width=12)

    best_rmse = min(r["test_rmse"] for r in all_res)

    for r in all_res:
        flag = " ★" if r["test_rmse"] == best_rmse else ""
        t.add_row(
            r["model"] + flag,
            f"{r['params']:,}",
            f"[bold green]{r['test_rmse']:.4f}[/bold green]" if r["test_rmse"] == best_rmse
            else f"{r['test_rmse']:.4f}",
            f"{r['test_mae']:.4f}",
            f"{r['test_r2']:.4f}",
            f"{r['wall_time']/60:.1f} min",
        )

    console.print(t)

    # save
    os.makedirs("checkpoints", exist_ok=True)
    with open("checkpoints/benchmark_results.json", "w") as f:
        json.dump(all_res, f, indent=2)
    console.print("\n[dim]Saved → checkpoints/benchmark_results.json[/dim]")


if __name__ == "__main__":
    main()
