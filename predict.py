"""
predict.py
Load a trained model checkpoint and run inference.

Modes:
    python predict.py                          # interactive REPL
    python predict.py --smiles "CCO"           # one-shot prediction
    python predict.py --smiles "CCO" --arch MPNN
    python predict.py --file molecules.txt     # batch from file (one SMILES per line)
    python predict.py --examples               # predict 10 well-known drugs

The checkpoint is loaded from  checkpoints/<ARCH>_best.pt
"""

import argparse
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import torch
from rich.console import Console
from rich.panel import Panel

console = Console()


def parse_args():
    p = argparse.ArgumentParser(
        description="Molecular solubility predictor"
    )
    p.add_argument("--arch",     default="GCN", choices=["GCN","GAT","MPNN"],
                   help="Architecture whose checkpoint to load")
    p.add_argument("--smiles",   default=None,
                   help="Single SMILES to predict (non-interactive mode)")
    p.add_argument("--file",     default=None,
                   help="Text file with one SMILES (or name=SMILES) per line")
    p.add_argument("--examples", action="store_true",
                   help="Predict solubility for built-in example molecules")
    p.add_argument("--save_dir", default="checkpoints")
    p.add_argument("--hidden",   type=int,   default=128)
    p.add_argument("--layers",   type=int,   default=3)
    p.add_argument("--dropout",  type=float, default=0.2)
    return p.parse_args()


def load_model(arch, save_dir, hidden, layers, dropout):
    from dataset import NUM_ATOM_FEATURES, NUM_EDGE_FEATURES
    from gcn import build_model

    ckpt = os.path.join(save_dir, f"{arch}_best.pt")
    if not os.path.exists(ckpt):
        console.print(
            f"\n[red]✗ Checkpoint not found: {ckpt}[/red]\n"
            f"  Train first with:  [bold cyan]python train.py --arch {arch}[/bold cyan]\n"
        )
        sys.exit(1)

    model = build_model(
        arch        = arch,
        in_channels = NUM_ATOM_FEATURES,
        edge_dim    = NUM_EDGE_FEATURES,
        hidden_channels = hidden,
        num_layers  = layers,
        dropout     = dropout,
    )
    state = torch.load(ckpt, map_location="cpu")
    model.load_state_dict(state)
    model.eval()
    console.print(
        f"  [green]✓[/green] Loaded [bold cyan]{arch}[/bold cyan] "
        f"from [dim]{ckpt}[/dim]\n"
    )
    return model


def one_shot(model, smiles: str):
    from interactive import predict_smiles, display_prediction, mol_info
    pred = predict_smiles(model, smiles, torch.device("cpu"))
    if pred is None:
        console.print(f"[red]✗ Invalid SMILES: {smiles!r}[/red]")
        sys.exit(1)
    info = mol_info(smiles)
    display_prediction(smiles, pred, info)


def batch_file(model, path: str):
    from interactive import predict_smiles, mol_info, display_comparison, solubility_class

    if not os.path.exists(path):
        console.print(f"[red]✗ File not found: {path}[/red]")
        sys.exit(1)

    results = []
    with open(path) as f:
        lines = [l.strip() for l in f if l.strip() and not l.startswith("#")]

    console.print(f"  Processing [yellow]{len(lines)}[/yellow] molecules…\n")
    for line in lines:
        name, smiles = None, line
        if "=" in line and len(line.split("=")[0]) < 40:
            parts = line.split("=", 1)
            name, smiles = parts[0].strip(), parts[1].strip()

        pred = predict_smiles(model, smiles, torch.device("cpu"))
        if pred is None:
            console.print(f"  [red]✗[/red] Skipping invalid SMILES: {smiles[:60]}")
            continue
        info = mol_info(smiles)
        entry = {"smiles": smiles, "log_s": pred, **info}
        if name:
            entry["name"] = name
        cls_l, cls_c, _ = solubility_class(pred)
        console.print(
            f"  [cyan]{(name or smiles)[:35]:<36}[/cyan]  "
            f"[{cls_c}]{pred:+.3f}  {cls_l}[/{cls_c}]"
        )
        results.append(entry)

    if results:
        display_comparison(results)


def main():
    args = parse_args()

    console.print(Panel(
        "[bold cyan]Molecular Solubility Predictor[/bold cyan]\n"
        "[dim]GCN · ESOL Dataset · log(mol/L)[/dim]",
        border_style="cyan",
        padding=(0, 4),
    ))

    model = load_model(args.arch, args.save_dir, args.hidden, args.layers, args.dropout)

    if args.smiles:
        one_shot(model, args.smiles)

    elif args.file:
        batch_file(model, args.file)

    elif args.examples:
        from interactive import EXAMPLE_MOLECULES, predict_smiles, mol_info, display_comparison, solubility_class
        results = []
        console.rule("[bold]Built-in Examples[/bold]")
        for name, smi in EXAMPLE_MOLECULES.items():
            pred = predict_smiles(model, smi, torch.device("cpu"))
            if pred is None:
                continue
            info = mol_info(smi)
            cls_l, cls_c, _ = solubility_class(pred)
            console.print(
                f"  [cyan]{name:<14}[/cyan]  "
                f"[{cls_c}]{pred:+.3f}  {cls_l}[/{cls_c}]"
            )
            results.append({"name": name, "smiles": smi, "log_s": pred, **info})
        display_comparison(results)

    else:
        # interactive REPL
        from interactive import run_interactive
        run_interactive(model, device_str="cpu")


if __name__ == "__main__":
    main()
