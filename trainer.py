"""
utils/trainer.py
Training + evaluation loop with rich live display.
"""

import time
import math
import os
import json
from typing import Optional

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch_geometric.loader import DataLoader

from rich.console import Console
from rich.live import Live
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.columns import Columns
from rich import box

console = Console()


# ── Metrics ───────────────────────────────────────────────────────────────────
def rmse(pred, true):
    return math.sqrt(((pred - true) ** 2).mean().item())

def mae(pred, true):
    return (pred - true).abs().mean().item()

def r2(pred, true):
    ss_res = ((true - pred) ** 2).sum().item()
    ss_tot = ((true - true.mean()) ** 2).sum().item()
    return 1 - ss_res / (ss_tot + 1e-9)


# ── Build rich progress table ─────────────────────────────────────────────────
def make_epoch_table(history: list[dict]) -> Table:
    t = Table(
        title="[bold cyan]Training Log[/bold cyan]",
        box=box.MINIMAL_HEAVY_HEAD,
        header_style="bold magenta",
        show_lines=False,
        expand=True,
    )
    t.add_column("Epoch", justify="right",  style="dim",       width=7)
    t.add_column("LR",    justify="right",  style="cyan",      width=10)
    t.add_column("Train RMSE", justify="right", style="yellow",width=12)
    t.add_column("Val RMSE",   justify="right", style="green", width=12)
    t.add_column("Val MAE",    justify="right", style="blue",  width=10)
    t.add_column("Val R²",     justify="right", style="white", width=10)
    t.add_column("Time (s)",   justify="right", style="dim",   width=10)
    t.add_column("",           justify="left",  style="bold",  width=4)

    best_val = min(h["val_rmse"] for h in history) if history else float("inf")

    for h in history[-20:]:   # show last 20
        flag = "★" if h["val_rmse"] == best_val else ""
        t.add_row(
            str(h["epoch"]),
            f"{h['lr']:.2e}",
            f"{h['train_rmse']:.4f}",
            f"[bold green]{h['val_rmse']:.4f}[/bold green]" if flag else f"{h['val_rmse']:.4f}",
            f"{h['val_mae']:.4f}",
            f"{h['val_r2']:.4f}",
            f"{h['time']:.1f}",
            flag,
        )
    return t


# ── One-epoch pass ─────────────────────────────────────────────────────────────
def run_epoch(model, loader, optimizer, device, train: bool):
    model.train(train)
    all_pred, all_true = [], []
    total_loss = 0.0
    criterion  = nn.MSELoss()

    with torch.set_grad_enabled(train):
        for batch in loader:
            batch = batch.to(device)

            kwargs = dict(
                x          = batch.x,
                edge_index  = batch.edge_index,
                batch      = batch.batch,
            )
            if hasattr(batch, "edge_attr") and batch.edge_attr is not None:
                kwargs["edge_attr"] = batch.edge_attr

            pred = model(**kwargs).squeeze(-1)
            true = batch.y.squeeze(-1)

            loss = criterion(pred, true)
            if train:
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            total_loss += loss.item() * len(true)
            all_pred.append(pred.detach().cpu())
            all_true.append(true.detach().cpu())

    all_pred = torch.cat(all_pred)
    all_true = torch.cat(all_true)
    return rmse(all_pred, all_true), mae(all_pred, all_true), r2(all_pred, all_true)


# ── Main trainer ───────────────────────────────────────────────────────────────
def train(
    model,
    train_data,
    val_data,
    test_data,
    *,
    epochs:     int   = 150,
    batch_size: int   = 32,
    lr:         float = 1e-3,
    weight_decay: float = 1e-4,
    patience:   int   = 30,
    save_dir:   str   = "checkpoints",
    device_str: str   = "cpu",
):
    os.makedirs(save_dir, exist_ok=True)
    device = torch.device(device_str)
    model  = model.to(device)

    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True)
    val_loader   = DataLoader(val_data,   batch_size=batch_size)
    test_loader  = DataLoader(test_data,  batch_size=batch_size)

    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=epochs, eta_min=lr * 0.01)

    best_val_rmse = float("inf")
    patience_cnt  = 0
    history       = []
    ckpt_path     = os.path.join(save_dir, f"{model.name}_best.pt")

    console.rule(f"[bold cyan]Training {model.name} — {epochs} epochs[/bold cyan]")
    console.print(
        f"  Device: [yellow]{device}[/yellow]  "
        f"Params: [yellow]{sum(p.numel() for p in model.parameters()):,}[/yellow]  "
        f"Train: [yellow]{len(train_data)}[/yellow]  "
        f"Val: [yellow]{len(val_data)}[/yellow]  "
        f"Test: [yellow]{len(test_data)}[/yellow]\n"
    )

    with Live(console=console, refresh_per_second=4) as live:
        for epoch in range(1, epochs + 1):
            t0 = time.time()

            tr_rmse, _, _                = run_epoch(model, train_loader, optimizer, device, train=True)
            vl_rmse, vl_mae, vl_r2       = run_epoch(model, val_loader,   None,      device, train=False)
            scheduler.step()

            elapsed = time.time() - t0
            lr_now  = scheduler.get_last_lr()[0]

            history.append({
                "epoch": epoch, "lr": lr_now,
                "train_rmse": tr_rmse,
                "val_rmse":   vl_rmse, "val_mae": vl_mae, "val_r2": vl_r2,
                "time": elapsed,
            })

            # ── checkpoint ──
            if vl_rmse < best_val_rmse:
                best_val_rmse = vl_rmse
                patience_cnt  = 0
                torch.save(model.state_dict(), ckpt_path)
            else:
                patience_cnt += 1

            live.update(make_epoch_table(history))

            if patience_cnt >= patience:
                console.print(
                    f"\n[yellow]Early stopping at epoch {epoch} "
                    f"(best val RMSE = {best_val_rmse:.4f})[/yellow]"
                )
                break

    # ── final test evaluation ──────────────────────────────────────────────
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    ts_rmse, ts_mae, ts_r2 = run_epoch(model, test_loader, None, device, train=False)

    results = {
        "model":      model.name,
        "best_val_rmse": best_val_rmse,
        "test_rmse":  ts_rmse,
        "test_mae":   ts_mae,
        "test_r2":    ts_r2,
        "epochs_run": len(history),
    }

    # save history
    with open(os.path.join(save_dir, f"{model.name}_history.json"), "w") as f:
        json.dump({"history": history, "results": results}, f, indent=2)

    _print_results(results)
    return model, results, history


def _print_results(r: dict):
    console.print()
    panel = Panel(
        f"  [bold white]Model:[/bold white]       {r['model']}\n"
        f"  [bold white]Best Val RMSE:[/bold white] [cyan]{r['best_val_rmse']:.4f}[/cyan]\n"
        f"  [bold white]Test RMSE:[/bold white]   [green]{r['test_rmse']:.4f}[/green]\n"
        f"  [bold white]Test MAE:[/bold white]    [blue]{r['test_mae']:.4f}[/blue]\n"
        f"  [bold white]Test R²:[/bold white]     [magenta]{r['test_r2']:.4f}[/magenta]\n"
        f"  [bold white]Epochs:[/bold white]      {r['epochs_run']}",
        title="[bold cyan]━━  Final Results  ━━[/bold cyan]",
        border_style="cyan",
        padding=(1, 4),
    )
    console.print(panel)
