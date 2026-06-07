"""
utils/interactive.py
Interactive CLI session:
  • Predict solubility for any SMILES string
  • Compare multiple molecules
  • Describe what atoms/bonds are present
  • Show solubility class (very soluble → insoluble)
"""

import os
import sys
import math
import torch
import numpy as np
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich.text import Text
from rich.prompt import Prompt
from rich.columns import Columns
from rich.rule import Rule
from rich import box

console = Console()

# ── Solubility scale (log mol/L) ──────────────────────────────────────────────
SOLUBILITY_CLASSES = [
    ( 0.0,  math.inf,  "Highly Soluble",     "bold green",  "◆◆◆◆◆"),
    (-1.0,  0.0,       "Soluble",             "green",       "◆◆◆◆◇"),
    (-2.0, -1.0,       "Slightly Soluble",    "yellow",      "◆◆◆◇◇"),
    (-3.0, -2.0,       "Poorly Soluble",      "orange3",     "◆◆◇◇◇"),
    (-4.0, -3.0,       "Slightly Insoluble",  "red3",        "◆◇◇◇◇"),
    (-math.inf,-4.0,   "Insoluble",           "bold red",    "◇◇◇◇◇"),
]

def solubility_class(log_s: float):
    for lo, hi, label, color, bars in SOLUBILITY_CLASSES:
        if lo <= log_s < hi:
            return label, color, bars
    return "Unknown", "dim", "?????    "

def mg_per_ml(log_s: float, mw: float = 200.0) -> str:
    """Approximate mg/mL given a typical molecular weight."""
    try:
        s_mol = 10 ** log_s        # mol/L
        s_mg  = s_mol * mw * 1000  # mg / 1000 mL → mg/mL? no: mol/L * g/mol = g/L
        s_gL  = s_mol * mw         # g/L
        if s_gL >= 1:
            return f"{s_gL:.2f} g/L"
        elif s_gL * 1000 >= 1:
            return f"{s_gL*1000:.2f} mg/L"
        else:
            return f"{s_gL*1e6:.2f} µg/L"
    except Exception:
        return "N/A"


# ── Molecule info via RDKit ────────────────────────────────────────────────────
def mol_info(smiles: str) -> dict:
    try:
        from rdkit import Chem
        from rdkit.Chem import Descriptors, rdMolDescriptors
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return {}
        return {
            "atoms":       mol.GetNumAtoms(),
            "bonds":       mol.GetNumBonds(),
            "mol_weight":  Descriptors.MolWt(mol),
            "logP":        Descriptors.MolLogP(mol),
            "hbd":         rdMolDescriptors.CalcNumHBD(mol),
            "hba":         rdMolDescriptors.CalcNumHBA(mol),
            "rot_bonds":   rdMolDescriptors.CalcNumRotatableBonds(mol),
            "rings":       rdMolDescriptors.CalcNumRings(mol),
            "tpsa":        Descriptors.TPSA(mol),
            "formula":     rdMolDescriptors.CalcMolFormula(mol),
            "aromatic_rings": rdMolDescriptors.CalcNumAromaticRings(mol),
        }
    except Exception:
        return {}


# ── Single prediction display ─────────────────────────────────────────────────
def display_prediction(smiles: str, pred_log_s: float, info: dict):
    cls_label, cls_color, cls_bars = solubility_class(pred_log_s)
    mw = info.get("mol_weight", 200.0)
    conc_str = mg_per_ml(pred_log_s, mw)

    # header panel
    console.print()
    console.print(Panel(
        f"[bold white]SMILES:[/bold white]  [cyan]{smiles}[/cyan]\n"
        f"[bold white]Formula:[/bold white] [white]{info.get('formula','?')}[/white]",
        title="[bold]Molecule[/bold]",
        border_style="dim",
        padding=(0, 2),
    ))

    # prediction panel
    pred_text = (
        f"  [bold white]log S =[/bold white] [{cls_color}]{pred_log_s:+.3f}[/{cls_color}]  "
        f"[dim](log mol/L)[/dim]\n"
        f"  [bold white]Approx conc =[/bold white] [white]{conc_str}[/white]  "
        f"[dim](MW≈{mw:.0f} g/mol)[/dim]\n\n"
        f"  [{cls_color}]{cls_bars}[/{cls_color}]  [{cls_color}]{cls_label}[/{cls_color}]"
    )
    console.print(Panel(
        pred_text,
        title="[bold cyan]Solubility Prediction[/bold cyan]",
        border_style="cyan",
        padding=(1, 2),
    ))

    if info:
        # Lipinski / descriptor table
        t = Table(box=box.SIMPLE, header_style="bold magenta", show_header=True)
        t.add_column("Property",  style="dim white", width=22)
        t.add_column("Value",     style="white",     width=12)
        t.add_column("",          style="dim",       width=20)

        def lip_ok(val, threshold, reverse=False):
            ok = (val <= threshold) if not reverse else (val >= threshold)
            return "[green]✓[/green]" if ok else "[red]✗[/red]"

        t.add_row("Molecular Weight",  f"{info.get('mol_weight',0):.1f} Da",
                  lip_ok(info.get('mol_weight',999), 500) + " Lipinski ≤500")
        t.add_row("LogP",              f"{info.get('logP',0):.2f}",
                  lip_ok(info.get('logP',999), 5) + " Lipinski ≤5")
        t.add_row("H-Bond Donors",     str(info.get('hbd','?')),
                  lip_ok(info.get('hbd',999), 5) + " Lipinski ≤5")
        t.add_row("H-Bond Acceptors",  str(info.get('hba','?')),
                  lip_ok(info.get('hba',999), 10) + " Lipinski ≤10")
        t.add_row("Rotatable Bonds",   str(info.get('rot_bonds','?')), "")
        t.add_row("Rings",             str(info.get('rings','?')),     "")
        t.add_row("Aromatic Rings",    str(info.get('aromatic_rings','?')), "")
        t.add_row("TPSA",              f"{info.get('tpsa',0):.1f} Å²", "")
        t.add_row("Atoms",             str(info.get('atoms','?')),  "")
        t.add_row("Bonds",             str(info.get('bonds','?')),  "")

        console.print(Panel(t, title="[bold]Molecular Descriptors[/bold]",
                            border_style="dim", padding=(0, 1)))


# ── Comparison table for multiple molecules ───────────────────────────────────
def display_comparison(results: list[dict]):
    console.print()
    console.rule("[bold cyan]  Comparison Table  [/bold cyan]")
    t = Table(
        box=box.MINIMAL_HEAVY_HEAD,
        header_style="bold magenta",
        show_lines=True,
        expand=True,
    )
    t.add_column("#",          justify="right",  style="dim",      width=4)
    t.add_column("Name/SMILES",justify="left",   style="cyan",     width=30)
    t.add_column("Formula",    justify="left",   style="white",    width=12)
    t.add_column("log S",      justify="right",  style="bold",     width=10)
    t.add_column("Class",      justify="left",   style="",         width=22)
    t.add_column("MW (Da)",    justify="right",  style="dim",      width=10)
    t.add_column("LogP",       justify="right",  style="dim",      width=8)

    # sort by log S descending
    results_sorted = sorted(results, key=lambda x: x["log_s"], reverse=True)

    for i, r in enumerate(results_sorted, 1):
        cls_label, cls_color, cls_bars = solubility_class(r["log_s"])
        t.add_row(
            str(i),
            r.get("name", r["smiles"])[:29],
            r.get("formula", "?"),
            f"[{cls_color}]{r['log_s']:+.3f}[/{cls_color}]",
            f"[{cls_color}]{cls_bars}  {cls_label}[/{cls_color}]",
            f"{r.get('mol_weight', 0):.1f}" if r.get("mol_weight") else "?",
            f"{r.get('logP', 0):.2f}" if r.get("logP") is not None else "?",
        )
    console.print(t)


# ── SMILES examples library ───────────────────────────────────────────────────
EXAMPLE_MOLECULES = {
    "aspirin":      "CC(=O)Oc1ccccc1C(=O)O",
    "caffeine":     "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
    "ibuprofen":    "CC(C)Cc1ccc(cc1)C(C)C(=O)O",
    "glucose":      "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O",
    "ethanol":      "CCO",
    "cholesterol":  "CC(C)CCCC(C)[C@@H]1CC[C@@H]2[C@@]1(CC[C@H]3[C@H]2CC=C4[C@@]3(CC[C@@H](C4)O)C)C",
    "morphine":     "OC1=CC=C2C[C@H]3N(CC[C@@]45[C@@H]3Oc1c24)CC5=O",  # simplified
    "paracetamol":  "CC(=O)Nc1ccc(O)cc1",
    "penicillin":   "CC1([C@@H](N2[C@H](S1)[C@@H](C2=O)NC(=O)Cc1ccccc1)C(=O)O)C",
    "taxol":        "O=C(O[C@@H]1C[C@]2(OC(=O)c3ccccc3)[C@H](OC(C)=O)[C@@]3(O)C[C@@H](OC(=O)[C@H](O)[C@@H](NC(=O)c4ccccc4)c5ccccc5)[C@](C)(O)[C@@H](O[C@@H]3[C@@H]12)C=C)c6ccccc6",
}


# ── Predict single SMILES ─────────────────────────────────────────────────────
def predict_smiles(model, smiles: str, device: torch.device) -> float | None:
    from dataset import smiles_to_graph
    from torch_geometric.data import Batch

    g = smiles_to_graph(smiles)
    if g is None:
        return None
    g.batch = torch.zeros(g.x.shape[0], dtype=torch.long)
    g = g.to(device)

    model.eval()
    with torch.no_grad():
        kw = dict(x=g.x, edge_index=g.edge_index, batch=g.batch)
        if hasattr(g, "edge_attr") and g.edge_attr is not None:
            kw["edge_attr"] = g.edge_attr
        pred = model(**kw).item()
    return pred


# ── Main interactive loop ─────────────────────────────────────────────────────
def run_interactive(model, device_str: str = "cpu"):
    device = torch.device(device_str)
    model  = model.eval().to(device)

    console.clear()
    console.print(Panel(
        "[bold cyan]GCN Molecular Solubility Predictor[/bold cyan]\n"
        "[dim]Enter any SMILES string to predict aqueous solubility (log mol/L)\n"
        "Commands: [white]examples[/white] · [white]compare[/white] · [white]help[/white] · [white]quit[/white][/dim]",
        border_style="cyan",
        padding=(1, 4),
    ))

    batch_mode = False
    batch_results = []

    while True:
        console.print()
        try:
            cmd = Prompt.ask(
                "[bold cyan]mol>[/bold cyan]",
                default="",
            ).strip()
        except (KeyboardInterrupt, EOFError):
            console.print("\n[dim]Goodbye![/dim]")
            break

        if not cmd:
            continue

        # ── commands ──────────────────────────────────────────────────────
        if cmd.lower() in ("quit", "exit", "q"):
            console.print("[dim]Goodbye![/dim]")
            break

        elif cmd.lower() == "help":
            help_table = Table(box=box.SIMPLE, show_header=False)
            help_table.add_column("cmd",  style="cyan",  width=18)
            help_table.add_column("desc", style="white", width=50)
            for row in [
                ("examples",         "Predict solubility for 10 known drugs"),
                ("compare",          "Start batch comparison mode"),
                ("done",             "Finish batch comparison and display table"),
                ("<SMILES>",         "Predict solubility for that molecule"),
                ("<name>=<SMILES>",  "Name the molecule in comparison mode"),
                ("quit / q",         "Exit"),
            ]:
                help_table.add_row(*row)
            console.print(Panel(help_table, title="[bold]Help[/bold]", border_style="dim"))

        elif cmd.lower() == "examples":
            console.rule("[bold]Running Examples[/bold]")
            ex_results = []
            for name, smi in EXAMPLE_MOLECULES.items():
                pred = predict_smiles(model, smi, device)
                if pred is None:
                    console.print(f"[red]Invalid SMILES for {name}[/red]")
                    continue
                info = mol_info(smi)
                ex_results.append({
                    "name": name, "smiles": smi, "log_s": pred,
                    **info
                })
                console.print(
                    f"  [cyan]{name:<14}[/cyan]  "
                    f"[white]{pred:+.3f}[/white]  "
                    f"[dim]{solubility_class(pred)[0]}[/dim]"
                )
            display_comparison(ex_results)

        elif cmd.lower() == "compare":
            batch_mode = True
            batch_results = []
            console.print(
                "[yellow]Batch mode ON — enter molecules one by one.\n"
                "Use  name=SMILES  to label them.\n"
                "Type [bold]done[/bold] to display comparison table.[/yellow]"
            )

        elif cmd.lower() == "done":
            if not batch_results:
                console.print("[dim]No molecules in batch.[/dim]")
            else:
                display_comparison(batch_results)
            batch_mode = False
            batch_results = []

        else:
            # parse   name=SMILES   or just   SMILES
            name, smiles = None, cmd
            if "=" in cmd and not cmd.startswith("C") and len(cmd.split("=")[0]) < 30:
                parts = cmd.split("=", 1)
                name, smiles = parts[0].strip(), parts[1].strip()

            pred = predict_smiles(model, smiles, device)
            if pred is None:
                console.print(f"[red]✗ Invalid SMILES: {smiles!r}[/red]")
                console.print("[dim]  Tip: use Kekulé or aromatic SMILES (e.g. c1ccccc1 for benzene)[/dim]")
                continue

            info = mol_info(smiles)

            if batch_mode:
                entry = {"smiles": smiles, "log_s": pred, **info}
                if name:
                    entry["name"] = name
                batch_results.append(entry)
                cls_l, cls_c, cls_b = solubility_class(pred)
                console.print(
                    f"  [dim]#{len(batch_results):>2}[/dim]  "
                    f"[cyan]{(name or smiles)[:30]}[/cyan]  "
                    f"[{cls_c}]{pred:+.3f}  {cls_l}[/{cls_c}]"
                )
            else:
                display_prediction(smiles, pred, info)
