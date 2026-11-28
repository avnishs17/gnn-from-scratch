"""Train a two-layer GCN on Cora, or compare a few model variants."""

import argparse
import copy
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid

from model import GCN, MLP, build_normalized_adjacency

EPOCHS = 200
LEARNING_RATE = 0.01
WEIGHT_DECAY = 5e-4
DROPOUT = 0.5
SEEDS = (42, 43, 44)


def set_seed(seed):
    torch.manual_seed(seed)


def load_cora():
    dataset = Planetoid(root="data/Cora", name="Cora")
    data = dataset[0]
    print(f"Nodes: {data.num_nodes}")
    print(f"Edges: {data.num_edges}")
    print(f"Features per node: {dataset.num_features}")
    print(f"Classes: {dataset.num_classes}")
    print(f"Train/val/test: {data.train_mask.sum().item()}/"
          f"{data.val_mask.sum().item()}/{data.test_mask.sum().item()}")
    return data, dataset.num_features, dataset.num_classes


@torch.no_grad()
def evaluate(model, data, adjacency, mask):
    model.eval()
    logits = model(data.x, adjacency)
    loss = F.cross_entropy(logits[mask], data.y[mask]).item()
    accuracy = (logits[mask].argmax(dim=1) == data.y[mask]).float().mean().item()
    return loss, accuracy


def train(model, data, adjacency, verbose=False):
    optimizer = torch.optim.Adam(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_acc, best_state = -1.0, None

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        logits = model(data.x, adjacency)
        loss = F.cross_entropy(logits[data.train_mask], data.y[data.train_mask])
        loss.backward()
        optimizer.step()

        val_loss, val_acc = evaluate(model, data, adjacency, data.val_mask)
        history["train_loss"].append(loss.item())
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            best_state = copy.deepcopy(model.state_dict())

        if verbose and epoch % 20 == 0:
            print(f"Epoch {epoch:3d} | train loss {loss.item():.4f} | "
                  f"val loss {val_loss:.4f} | val acc {val_acc:.4f}")

    model.load_state_dict(best_state)
    _, test_acc = evaluate(model, data, adjacency, data.test_mask)
    return history, best_val_acc, test_acc


def plot_curves(history, path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, (loss_ax, acc_ax) = plt.subplots(1, 2, figsize=(10, 4))

    loss_ax.plot(epochs, history["train_loss"], label="train")
    loss_ax.plot(epochs, history["val_loss"], label="validation")
    loss_ax.set_xlabel("Epoch")
    loss_ax.set_ylabel("Cross-entropy loss")
    loss_ax.set_title("Loss")
    loss_ax.legend()

    acc_ax.plot(epochs, history["val_acc"])
    acc_ax.set_xlabel("Epoch")
    acc_ax.set_ylabel("Accuracy")
    acc_ax.set_title("Validation accuracy")

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def run_experiments(data, num_features, num_classes, adjacency):
    configs = [
        ("GCN, 1 layer", 1, 16, True),
        ("GCN, 2 layers", 2, 16, True),
        ("GCN, 3 layers", 3, 16, True),
        ("GCN, 2 layers, hidden 64", 2, 64, True),
        ("MLP, no graph edges", 2, 16, False),
    ]

    print(f"{'Model':<26} {'Validation accuracy':<24} {'Test accuracy'}")
    # Checkpoints and comparisons use validation accuracy; test is only reported.
    for name, num_layers, hidden, use_graph in configs:
        val_accs, test_accs = [], []
        for seed in SEEDS:
            set_seed(seed)
            if use_graph:
                model = GCN(num_features, hidden, num_classes, num_layers, DROPOUT)
                graph = adjacency
            else:
                model = MLP(num_features, hidden, num_classes, num_layers, DROPOUT)
                graph = None
            model = model.to(data.x.device)
            _, val_acc, test_acc = train(model, data, graph)
            val_accs.append(val_acc)
            test_accs.append(test_acc)
        val_cell = f"{mean(val_accs):.3f} ± {stdev(val_accs):.3f}"
        test_cell = f"{mean(test_accs):.3f} ± {stdev(test_accs):.3f}"
        print(f"{name:<26} {val_cell:<20} {test_cell}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiments", action="store_true",
                        help="compare depth, width, and the MLP baseline")
    args = parser.parse_args()

    set_seed(SEEDS[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")
    data, num_features, num_classes = load_cora()
    data = data.to(device)

    adjacency = build_normalized_adjacency(data.edge_index, data.num_nodes).to(device)
    print(f"Normalized adjacency: {adjacency._nnz()} non-zero entries")

    if args.experiments:
        run_experiments(data, num_features, num_classes, adjacency)
        return

    model = GCN(num_features, 16, num_classes, num_layers=2, dropout=DROPOUT).to(device)
    history, val_acc, test_acc = train(model, data, adjacency, verbose=True)
    print(f"Best validation accuracy: {val_acc:.4f}")
    print(f"Test accuracy: {test_acc:.4f}")

    Path("results").mkdir(exist_ok=True)
    plot_curves(history, "results/training_curves.png")
    torch.save(model.state_dict(), "results/gcn_cora.pt")
    print("Saved results/training_curves.png and results/gcn_cora.pt")


if __name__ == "__main__":
    main()
