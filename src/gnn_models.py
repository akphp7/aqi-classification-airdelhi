"""
Hand-rolled GCN and GraphSAGE layers for direct AQI classification on the
sensor graph built in src/graph_utils.py.

Deliberately plain PyTorch, not PyTorch Geometric -- see
docs/RP_Research_Proposal_GNN_Extension.md Section 4.2 for why: at ~285
nodes this is a small graph, and a from-scratch implementation stays
directly defensible (every operation traces to a named formula) instead of
depending on an unfamiliar library's API under time pressure.

Two message-passing mechanisms, on purpose, not just one -- see
RP_Publication_Strength_Strategy.md Section 4 item 2 for the reasoning:
  - GCNLayer: the standard Kipf & Welling propagation,
        X' = sigma( D_hat^(-1/2) (A + I) D_hat^(-1/2) X W )
    transductive by construction -- the normalized adjacency is fixed at
    training time over ALL nodes, including ones that will later be a
    held-out spatial fold.
  - SAGELayer: GraphSAGE-style mean aggregation,
        h_v = sigma( W_self x_v + W_neigh * mean_{u in N(v)}(x_u) )
    inductive by design -- a node's representation is computed the same way
    (self term + neighbor aggregate) regardless of which nodes are held
    out, which is exactly the property Phase C's leak-free evaluation
    needs. Running both, not just one, turns "we manually simulated an
    inductive setting" into "we compared architectures that handle this
    differently by design."
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, X: torch.Tensor, A_norm: torch.Tensor) -> torch.Tensor:
        """
        X: (..., N, in_dim); A_norm: (N, N), the precomputed
        D_hat^(-1/2)(A+I)D_hat^(-1/2) matrix from graph_utils.build_knn_adjacency.
        Broadcasts over any leading batch dim (e.g. a batch of per-hour-
        bucket snapshots), since torch.matmul broadcasts a 2D left operand
        against a batched right operand.
        """
        support = torch.matmul(A_norm, X)
        return self.linear(support)


class SAGELayer(nn.Module):
    def __init__(self, in_dim: int, out_dim: int):
        super().__init__()
        self.self_linear = nn.Linear(in_dim, out_dim)
        self.neigh_linear = nn.Linear(in_dim, out_dim)

    def forward(self, X: torch.Tensor, A_mean: torch.Tensor) -> torch.Tensor:
        """
        A_mean: (N, N), row-stochastic, NO self-loop -- pure neighbor mean
        (train_gnn.py builds this separately from A_norm: A_mean = A_sym /
        row_degree). The self term is handled by self_linear directly on X,
        not by adding a self-loop into A_mean, matching the standard
        GraphSAGE formulation (self and neighbor terms learned separately).
        """
        neigh = torch.matmul(A_mean, X)
        return self.self_linear(X) + self.neigh_linear(neigh)


class GraphClassifier(nn.Module):
    """
    Generic 2-layer node classifier over either layer type above. Produces
    per-node logits over the 6 AQI classes for every node in every snapshot
    passed in; the caller (train_gnn.py) gathers the specific (bucket, node)
    positions that correspond to actual labeled rows.
    """

    def __init__(self, layer_cls, in_dim: int, hidden_dim: int, num_classes: int, dropout: float = 0.3):
        super().__init__()
        self.layer1 = layer_cls(in_dim, hidden_dim)
        self.layer2 = layer_cls(hidden_dim, num_classes)
        self.dropout = nn.Dropout(dropout)

    def forward(self, X: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.layer1(X, A))
        h = self.dropout(h)
        return self.layer2(h, A)
