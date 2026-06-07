"""
data/dataset.py
Downloads the ESOL dataset and converts SMILES → molecular graphs for PyG.
Each atom becomes a node with rich chemical features.
Each bond becomes an edge with bond-type features.
"""

import os
import csv
import requests
import numpy as np
import torch
from torch_geometric.data import Data, InMemoryDataset
from rdkit import Chem
from rdkit.Chem import Descriptors, rdMolDescriptors
from rich.console import Console
from rich.progress import track

console = Console()

# ── Atom feature dimensions ─────────────────────────────────────────────────
ATOM_TYPES    = ['C','N','O','S','F','Si','P','Cl','Br','Mg','Na','Ca',
                 'Fe','As','Al','I','B','V','K','Tl','Yb','Sb','Sn',
                 'Ag','Pd','Co','Se','Ti','Zn','H','Li','Ge','Cu','Au',
                 'Ni','Cd','In','Mn','Zr','Cr','Pt','Hg','Pb','Unknown']
HYBRIDIZATIONS = [
    Chem.rdchem.HybridizationType.SP,
    Chem.rdchem.HybridizationType.SP2,
    Chem.rdchem.HybridizationType.SP3,
    Chem.rdchem.HybridizationType.SP3D,
    Chem.rdchem.HybridizationType.SP3D2,
]
BOND_TYPES = [
    Chem.rdchem.BondType.SINGLE,
    Chem.rdchem.BondType.DOUBLE,
    Chem.rdchem.BondType.TRIPLE,
    Chem.rdchem.BondType.AROMATIC,
]

NUM_ATOM_FEATURES = len(ATOM_TYPES) + 1 + len(HYBRIDIZATIONS) + 1 + 6  # +1 for each one_hot + 6 scalars
NUM_EDGE_FEATURES = len(BOND_TYPES) + 1 + 2                           # one-hot + conjugated + ring


def one_hot(value, choices):
    enc = [0] * (len(choices) + 1)
    try:
        enc[choices.index(value)] = 1
    except ValueError:
        enc[-1] = 1
    return enc


def atom_features(atom) -> list:
    """78-dim feature vector for one atom."""
    symbol = atom.GetSymbol()
    hyb    = atom.GetHybridization()

    feats  = one_hot(symbol, ATOM_TYPES)                            # 45
    feats += one_hot(hyb, HYBRIDIZATIONS)                           # 6
    feats += [
        atom.GetTotalDegree() / 10.0,                               # degree
        atom.GetFormalCharge() / 4.0,                               # charge
        atom.GetTotalNumHs() / 4.0,                                 # H count
        int(atom.GetIsAromatic()),                                   # aromatic
        int(atom.IsInRing()),                                        # in-ring
        (atom.GetAtomicNum() - 1) / 100.0,                          # atomic num
    ]
    return feats                                                     # dim = 57


def bond_features(bond) -> list:
    """7-dim feature vector for one bond."""
    bt = bond.GetBondType()
    feats  = one_hot(bt, BOND_TYPES)                                # 5
    feats += [
        int(bond.GetIsConjugated()),
        int(bond.IsInRing()),
    ]
    return feats                                                     # dim = 7


def smiles_to_graph(smiles: str) -> Data | None:
    """Convert a SMILES string to a PyG Data object."""
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None

    # ── Node features ──────────────────────────────────────────────────────
    x = torch.tensor(
        [atom_features(a) for a in mol.GetAtoms()],
        dtype=torch.float,
    )

    # ── Edge features (undirected → add both directions) ───────────────────
    edge_index, edge_attr = [], []
    for bond in mol.GetBonds():
        i, j = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        bf    = bond_features(bond)
        edge_index += [[i, j], [j, i]]
        edge_attr  += [bf, bf]

    if len(edge_index) == 0:
        # molecule with no bonds (single atom) — add self-loop
        edge_index = [[0, 0]]
        edge_attr  = [[0] * (len(BOND_TYPES) + 1 + 2)]

    edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
    edge_attr  = torch.tensor(edge_attr,  dtype=torch.float)

    return Data(x=x, edge_index=edge_index, edge_attr=edge_attr)


# ── ESOL Dataset ─────────────────────────────────────────────────────────────
ESOL_URL = (
    "https://deepchemdata.s3-us-west-1.amazonaws.com/datasets/delaney-processed.csv"
)
ESOL_FALLBACK = (
    "https://raw.githubusercontent.com/deepchem/deepchem/master/datasets/"
    "delaney-processed.csv"
)


class ESOLDataset(InMemoryDataset):
    """
    Delaney ESOL dataset — 1128 molecules with experimental aqueous
    solubility (log mol/L).  Target: 'measured log solubility in mols per litre'
    """

    def __init__(self, root: str = "data/esol", transform=None):
        super().__init__(root, transform)
        self.load(self.processed_paths[0])

    @property
    def raw_file_names(self):
        return ["delaney-processed.csv"]

    @property
    def processed_file_names(self):
        return ["esol_graphs.pt"]

    def download(self):
        dest = os.path.join(self.raw_dir, "delaney-processed.csv")
        console.print("[cyan]Downloading ESOL dataset…[/cyan]")
        for url in [ESOL_URL, ESOL_FALLBACK]:
            try:
                r = requests.get(url, timeout=30)
                r.raise_for_status()
                with open(dest, "wb") as f:
                    f.write(r.content)
                console.print(f"[green]✓ Downloaded from {url}[/green]")
                return
            except Exception as e:
                console.print(f"[yellow]⚠ {url} failed: {e}[/yellow]")
        raise RuntimeError("Could not download ESOL dataset from any source.")

    def process(self):
        csv_path = os.path.join(self.raw_dir, "delaney-processed.csv")
        graphs   = []
        skipped  = 0

        with open(csv_path, newline="", encoding="utf-8") as f:
            reader = list(csv.DictReader(f))

        target_col  = "measured log solubility in mols per litre"
        smiles_col  = "smiles"

        for row in track(reader, description="[cyan]Building graphs…"):
            smiles = row[smiles_col].strip()
            try:
                y = float(row[target_col])
            except (KeyError, ValueError):
                skipped += 1
                continue

            g = smiles_to_graph(smiles)
            if g is None:
                skipped += 1
                continue

            g.y      = torch.tensor([[y]], dtype=torch.float)
            g.smiles = smiles
            graphs.append(g)

        console.print(
            f"[green]✓ {len(graphs)} graphs built[/green]  "
            f"[dim]({skipped} skipped)[/dim]"
        )
        self.save(graphs, self.processed_paths[0])


def get_esol_splits(root: str = "data/esol", seed: int = 42):
    """Return train / val / test datasets (80/10/10 scaffold-free split)."""
    from torch_geometric.loader import DataLoader
    from sklearn.model_selection import train_test_split

    dataset = ESOLDataset(root=root)
    indices = list(range(len(dataset)))

    train_idx, test_idx = train_test_split(indices, test_size=0.2, random_state=seed)
    val_idx,   test_idx = train_test_split(test_idx, test_size=0.5, random_state=seed)

    return dataset[train_idx], dataset[val_idx], dataset[test_idx]
