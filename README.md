# GCN from scratch on Cora

A two-layer graph convolutional network for node classification on the Cora
citation dataset, written in plain PyTorch. PyTorch Geometric is only used to
load the dataset.

## Setup

```bash
uv venv
source .venv/bin/activate
uv pip install -r requirements.txt
```

## Run

```bash
python train.py
python train.py --experiments
```

`train.py` writes `results/training_curves.png` and `results/gcn_cora.pt`.

## Run on Colab

```bash
uv tool install google-colab-cli
colab new -s gnn --gpu T4
colab install -s gnn torch-geometric matplotlib
colab upload -s gnn model.py /content/model.py
colab upload -s gnn train.py /content/train.py
printf '%%run /content/train.py\n' | colab exec -s gnn
printf '%%run /content/train.py --experiments\n' | colab exec -s gnn
colab download -s gnn /content/results/training_curves.png results/training_curves.png
colab download -s gnn /content/results/gcn_cora.pt results/gcn_cora.pt
colab stop -s gnn
```
