"""A GCN layer and model built with plain PyTorch; PyG only loads Cora."""

import torch
import torch.nn as nn
import torch.nn.functional as F


def build_normalized_adjacency(edge_index, num_nodes):
    """Build D^-1/2 (A + I) D^-1/2 as a sparse tensor."""
    # Make citations undirected and add self-loops.
    loops = torch.arange(num_nodes, device=edge_index.device)
    row = torch.cat([edge_index[0], edge_index[1], loops])
    col = torch.cat([edge_index[1], edge_index[0], loops])
    indices = torch.unique(torch.stack([row, col]), dim=1)

    # Edge (i, j) gets weight 1 / sqrt(degree[i] * degree[j]).
    degree = torch.bincount(indices[0], minlength=num_nodes).float()
    degree_inv_sqrt = degree.pow(-0.5)
    values = degree_inv_sqrt[indices[0]] * degree_inv_sqrt[indices[1]]
    return torch.sparse_coo_tensor(indices, values, (num_nodes, num_nodes)).coalesce()


class GCNLayer(nn.Module):
    """Aggregate neighbours, then apply a learned feature transformation."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(in_channels, out_channels))
        self.bias = nn.Parameter(torch.zeros(out_channels))
        nn.init.xavier_uniform_(self.weight)

    def forward(self, x, adjacency):
        # A_hat @ X mixes features across edges; @ W learns the transformation.
        neighbours = torch.sparse.mm(adjacency, x)
        return neighbours @ self.weight + self.bias


class GCN(nn.Module):
    """A stack of GCN layers; the last layer outputs one logit per class."""

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.layers = nn.ModuleList(
            GCNLayer(dims[i], dims[i + 1]) for i in range(num_layers)
        )

    def forward(self, x, adjacency):
        for i, layer in enumerate(self.layers):
            x = layer(x, adjacency)
            if i < len(self.layers) - 1:  # no activation after the output layer
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x


class MLP(nn.Module):
    """The same network without message passing."""

    def __init__(self, in_channels, hidden_channels, out_channels, num_layers=2, dropout=0.5):
        super().__init__()
        self.dropout = dropout
        dims = [in_channels] + [hidden_channels] * (num_layers - 1) + [out_channels]
        self.layers = nn.ModuleList(
            nn.Linear(dims[i], dims[i + 1]) for i in range(num_layers)
        )

    def forward(self, x, adjacency=None):  # adjacency is ignored
        for i, layer in enumerate(self.layers):
            x = layer(x)
            if i < len(self.layers) - 1:
                x = F.relu(x)
                x = F.dropout(x, p=self.dropout, training=self.training)
        return x
