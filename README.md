# 🧪 Molecular GCN — Drug Solubility Prediction

> Predict aqueous solubility (log mol/L) of drug molecules using Graph Convolutional Networks.
> Molecules are represented as graphs: **atoms = nodes**, **bonds = edges**.
> Trained on the [ESOL / Delaney dataset](https://pubs.acs.org/doi/10.1021/ci034243x) (1128 molecules).

---

## Project Structure

```
mol_gcn/
├── train.py              ← Train a model (GCN / GAT / MPNN)
├── predict.py            ← Interactive CLI predictor + one-shot mode
├── benchmark.py          ← Compare all 3 architectures
├── molecules.txt         ← Sample batch input file
├── requirements.txt
│
├── data/
│   └── dataset.py        ← ESOL downloader + SMILES→graph converter
│
├── models/
│   └── gcn.py            ← GCNSolubility, GATSolubility, MPNNSolubility
│
└── utils/
    ├── trainer.py         ← Training loop with rich live display
    ├── visualize.py       ← Training curves, scatter plot, molecule grid
    └── interactive.py     ← Interactive REPL, comparison table, Lipinski check
```

---

## Setup

### 1. Create a virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux / macOS
source venv/bin/activate
```

### 2. Install PyTorch (CPU, i5-13500K optimised)

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

### 3. Install PyTorch Geometric

```bash
pip install torch-geometric
```

> If `torch-geometric` gives errors, try the wheel install:
> ```bash
> pip install pyg_lib torch_scatter torch_sparse torch_cluster torch_spline_conv \
>     -f https://data.pyg.org/whl/torch-2.3.0+cpu.html
> pip install torch-geometric
> ```

### 4. Install remaining dependencies

```bash
pip install rdkit pandas numpy scikit-learn matplotlib rich requests
```

---

## Quick Start

### Train (GCN — ~3 mins on i5-13500K)

```bash
python train.py
```

### Train with different architecture

```bash
python train.py --arch GAT
python train.py --arch MPNN
```

### Interactive predictor (after training)

```bash
python predict.py
```

You'll get a REPL prompt. Enter any SMILES string:

```
mol> CCO
mol> CC(=O)Oc1ccccc1C(=O)O
mol> examples
mol> compare
mol> aspirin=CC(=O)Oc1ccccc1C(=O)O
mol> done
mol> quit
```

### One-shot prediction

```bash
python predict.py --smiles "CC(=O)Oc1ccccc1C(=O)O"
python predict.py --smiles "Cn1cnc2c1c(=O)n(C)c(=O)n2C" --arch GAT
```

### Batch from file

```bash
python predict.py --file molecules.txt
```

### Predict built-in examples (10 drugs)

```bash
python predict.py --examples
```

### Benchmark all 3 architectures

```bash
python benchmark.py
# Quick run (50 epochs, smaller model):
python benchmark.py --quick
```

---

## Training Options

| Flag | Default | Description |
|------|---------|-------------|
| `--arch` | GCN | Architecture: GCN / GAT / MPNN |
| `--epochs` | 150 | Max training epochs |
| `--batch_size` | 32 | Mini-batch size |
| `--lr` | 1e-3 | Learning rate (cosine annealed) |
| `--hidden` | 128 | Hidden channels per layer |
| `--layers` | 3 | Number of GNN layers |
| `--dropout` | 0.2 | Dropout probability |
| `--patience` | 30 | Early stopping patience |
| `--no_plot` | — | Skip plot generation |

---

## Architecture Overview

### Atom Features (57-dim per node)

| Feature | Encoding | Dim |
|---------|----------|-----|
| Atom type | One-hot (44 elements + unknown) | 45 |
| Hybridization | One-hot (SP / SP2 / SP3 / SP3D / SP3D2) | 6 |
| Degree | Normalised scalar | 1 |
| Formal charge | Normalised scalar | 1 |
| H count | Normalised scalar | 1 |
| Aromaticity | Binary | 1 |
| In ring | Binary | 1 |
| Atomic number | Normalised scalar | 1 |

### Bond Features (7-dim per edge)

| Feature | Encoding | Dim |
|---------|----------|-----|
| Bond type | One-hot (single/double/triple/aromatic) | 5 |
| Conjugated | Binary | 1 |
| In ring | Binary | 1 |

### Models

**GCN** — Kipf & Welling (2017)
- 3× GCNConv with residual connections + BatchNorm + SiLU
- Mean+Max readout → 3-layer MLP

**GAT** — Graph Attention Network
- 3× GATConv with 4 attention heads
- Multi-head output → Mean+Max readout → MLP

**MPNN** — Message Passing NN (edge-aware)
- Edge MLP generates per-edge weight matrices
- Uses bond features explicitly
- Best for capturing bond-order effects

---

## Expected Results (ESOL, 80/10/10 split)

| Model | Test RMSE | Test MAE | Test R² |
|-------|-----------|----------|---------|
| GCN   | ~0.65     | ~0.49    | ~0.85   |
| GAT   | ~0.68     | ~0.51    | ~0.84   |
| MPNN  | ~0.63     | ~0.47    | ~0.87   |

> RMSE in log(mol/L). State-of-the-art is ~0.58 with deeper models.

---

## Output Files

After training:

```
checkpoints/
  GCN_best.pt           ← Best model weights
  GCN_history.json      ← Loss/metric history

plots/
  training_curves.png   ← RMSE, R², LR schedule
  prediction_scatter.png← Predicted vs actual + error distribution
  molecule_grid.png     ← 12 molecules coloured by solubility
```

---

## Interactive Mode Commands

| Command | Description |
|---------|-------------|
| `<SMILES>` | Predict solubility for that molecule |
| `name=<SMILES>` | Named molecule (used in comparison) |
| `examples` | Predict 10 known drugs (aspirin, caffeine, …) |
| `compare` | Start batch comparison mode |
| `done` | Display comparison table (after `compare`) |
| `help` | Show command reference |
| `quit` | Exit |

---

## Solubility Scale

| Class | log S (mol/L) | Example |
|-------|---------------|---------|
| Highly Soluble | > 0 | Glucose (+0.6) |
| Soluble | −1 to 0 | Ethanol (−0.2) |
| Slightly Soluble | −2 to −1 | Caffeine (−1.4) |
| Poorly Soluble | −3 to −2 | Aspirin (−2.0) |
| Slightly Insoluble | −4 to −3 | Ibuprofen (−3.7) |
| Insoluble | < −4 | Cholesterol (−5.7) |

---

## Tips for Custom Molecules

- Use [PubChem](https://pubchem.ncbi.nlm.nih.gov/) → search molecule → copy **Canonical SMILES**
- Use [ChemDraw](https://chemdraw.com/) to draw and export SMILES
- Validate SMILES at [smiles.cheminfo.org](https://smiles.cheminfo.org/)

---

## References

- Delaney, J.S. (2004). ESOL: Estimating Aqueous Solubility Directly from Molecular Structure. *J. Chem. Inf. Comput. Sci.*
- Kipf, T.N. & Welling, M. (2017). Semi-Supervised Classification with Graph Convolutional Networks. *ICLR 2017.*
- Veličković et al. (2018). Graph Attention Networks. *ICLR 2018.*
- Gilmer et al. (2017). Neural Message Passing for Quantum Chemistry. *ICML 2017.*
