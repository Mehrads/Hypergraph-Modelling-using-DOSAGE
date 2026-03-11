"""Assignment networks for learning subgraph membership.

Provides two options:
  1. DirectLogits: Learn corrections to CTODS initialization directly (minimal).
  2. AssignmentNetwork: GCN-based network that uses node features and structure.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DirectLogits(nn.Module):
    """Minimal parameterization: learn additive corrections to CTODS logits.

    Pi = L0 + Delta, where L0 is the CTODS initialization and Delta is learned.
    Start here; upgrade to AssignmentNetwork if this underfits.

    Args:
        n_nodes: Number of nodes in the graph.
        n_subgraphs: Number of subgraphs (K).
        init_logits: [n, K] tensor of initial logits from CTODS (optional).
    """

    def __init__(self, n_nodes, n_subgraphs, init_logits=None):
        super().__init__()
        if init_logits is not None:
            self.base_logits = nn.Parameter(init_logits.clone(), requires_grad=False)
            self.delta = nn.Parameter(torch.zeros_like(init_logits))
        else:
            self.base_logits = None
            self.delta = nn.Parameter(torch.zeros(n_nodes, n_subgraphs))

    def forward(self, X=None, adj=None):
        """Returns assignment logits [n, K]. X and adj are ignored."""
        if self.base_logits is not None:
            return self.base_logits + self.delta
        return self.delta


class AssignmentNetwork(nn.Module):
    """GCN-based assignment network that uses features and structure.

    Produces per-node logits for K subgraphs using a 2-layer GCN.
    Structure-aware: neighboring nodes tend to get similar assignments.

    Args:
        in_channels: Node feature dimension.
        hidden_channels: Hidden layer dimension.
        n_subgraphs: Number of subgraphs (K).
        init_logits: [n, K] initial logits from CTODS for bias initialization.
        drop_rate: Dropout rate.
    """

    def __init__(self, in_channels, hidden_channels, n_subgraphs,
                 init_logits=None, drop_rate=0.3):
        super().__init__()
        self.W1 = nn.Linear(in_channels, hidden_channels)
        self.W2 = nn.Linear(hidden_channels, n_subgraphs)
        self.drop_rate = drop_rate

        # Initialize bias of W2 from CTODS if provided
        if init_logits is not None:
            with torch.no_grad():
                mean_logits = init_logits.mean(dim=0)  # [K]
                self.W2.bias.copy_(mean_logits)

    def forward(self, X, adj, eps=1e-8):
        """Forward pass through 2-layer GCN.

        Args:
            X: [n, f] node features.
            adj: [n, n] adjacency matrix (with self-loops added internally).

        Returns:
            [n, K] assignment logits.
        """
        # Add self-loops: A_tilde = A + I
        n = adj.shape[0]
        if adj.is_sparse:
            eye_indices = torch.arange(n, device=adj.device)
            eye = torch.sparse_coo_tensor(
                torch.stack([eye_indices, eye_indices]),
                torch.ones(n, device=adj.device),
                size=(n, n)
            )
            A_tilde = adj + eye
            # Degree normalization: D^{-1/2} A_tilde D^{-1/2}
            D = torch.sparse.sum(A_tilde, dim=1).to_dense().clamp(min=eps)
            D_inv_sqrt = D.pow(-0.5)
            # For sparse: D^{-1/2} A_tilde D^{-1/2} X = D_inv_sqrt * (A_tilde @ (D_inv_sqrt * X))
            X_scaled = D_inv_sqrt.unsqueeze(1) * X
            AX = torch.sparse.mm(A_tilde, X_scaled)
            AX = D_inv_sqrt.unsqueeze(1) * AX
        else:
            A_tilde = adj + torch.eye(n, device=adj.device)
            D = A_tilde.sum(dim=1).clamp(min=eps)
            D_inv_sqrt = D.pow(-0.5)
            A_norm = D_inv_sqrt.unsqueeze(1) * A_tilde * D_inv_sqrt.unsqueeze(0)
            AX = torch.mm(A_norm, X)

        # Layer 1
        Z = F.relu(self.W1(AX))
        if self.drop_rate > 0 and self.training:
            Z = F.dropout(Z, p=self.drop_rate, training=True)

        # GCN propagation for layer 2
        if adj.is_sparse:
            Z_scaled = D_inv_sqrt.unsqueeze(1) * Z
            AZ = torch.sparse.mm(A_tilde, Z_scaled)
            AZ = D_inv_sqrt.unsqueeze(1) * AZ
        else:
            AZ = torch.mm(A_norm, Z)

        # Layer 2
        logits = self.W2(AZ)  # [n, K]
        return logits
