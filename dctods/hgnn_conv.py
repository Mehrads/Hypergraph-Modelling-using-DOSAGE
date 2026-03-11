"""Custom HGNN+ convolution that supports a differentiable incidence matrix H.

Unlike DHG's built-in HGNNP (which constructs H internally and doesn't allow
gradient flow through it), this implementation takes H as an explicit input
so that gradients can flow back to the assignment network.

Convolution formula (message-passing form):
  Step 1: Z_e = D_e^{-1} H^T D_v^{-1/2} X        (node -> hyperedge)
  Step 2: Z_e' = W_e * Z_e                         (hyperedge weighting)
  Step 3: X' = D_v^{-1/2} H Z_e'                   (hyperedge -> node)
  Step 4: X'' = sigma(X' @ Theta)                   (transform + activate)
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class HypergraphConv(nn.Module):
    """Single hypergraph convolution layer with differentiable incidence matrix.

    Args:
        in_channels: Input feature dimension.
        out_channels: Output feature dimension.
        use_bn: Whether to use batch normalization.
        drop_rate: Dropout rate.
        is_last: If True, skip activation (for output layer).
    """

    def __init__(self, in_channels, out_channels, use_bn=False, drop_rate=0.5, is_last=False):
        super().__init__()
        self.theta = nn.Linear(in_channels, out_channels)
        self.use_bn = use_bn
        self.drop_rate = drop_rate
        self.is_last = is_last

        if use_bn:
            self.bn = nn.BatchNorm1d(out_channels)

    def forward(self, X, H, eps=1e-8):
        """Forward pass with explicit incidence matrix.

        Args:
            X: [n, in_channels] node feature matrix.
            H: [n, m] incidence matrix (can have soft/continuous values).
            eps: Numerical stability for degree normalization.

        Returns:
            [n, out_channels] updated node features.
        """
        # Compute degree matrices
        # D_v[i,i] = sum_j H[i,j]  (vertex degree)
        # D_e[j,j] = sum_i H[i,j]  (hyperedge degree)
        D_v = H.sum(dim=1).clamp(min=eps)  # [n]
        D_e = H.sum(dim=0).clamp(min=eps)  # [m]

        D_v_inv_sqrt = D_v.pow(-0.5)  # [n]
        D_e_inv = D_e.pow(-1.0)       # [m]

        # Step 1: Node -> Hyperedge aggregation
        # Z_e = D_e^{-1} H^T D_v^{-1/2} X
        X_scaled = D_v_inv_sqrt.unsqueeze(1) * X           # [n, f] element-wise
        Z_e = torch.mm(H.t(), X_scaled)                    # [m, f]
        Z_e = D_e_inv.unsqueeze(1) * Z_e                   # [m, f]

        # Step 2: Hyperedge -> Node aggregation
        # X' = D_v^{-1/2} H Z_e
        X_new = torch.mm(H, Z_e)                           # [n, f]
        X_new = D_v_inv_sqrt.unsqueeze(1) * X_new           # [n, f]

        # Step 3: Linear transform
        X_new = self.theta(X_new)

        # Step 4: BN + Dropout + Activation
        if self.use_bn:
            X_new = self.bn(X_new)
        if not self.is_last and self.drop_rate > 0 and self.training:
            X_new = F.dropout(X_new, p=self.drop_rate, training=True)
        if not self.is_last:
            X_new = F.relu(X_new)

        return X_new


class DCTODS_HGNNP(nn.Module):
    """2-layer HGNN+ model with differentiable incidence matrix support.

    Args:
        in_channels: Number of input features.
        hidden_channels: Hidden dimension.
        out_channels: Number of output classes.
        use_bn: Use batch normalization.
        drop_rate: Dropout rate.
    """

    def __init__(self, in_channels, hidden_channels, out_channels,
                 use_bn=False, drop_rate=0.5):
        super().__init__()
        self.conv1 = HypergraphConv(in_channels, hidden_channels,
                                     use_bn=use_bn, drop_rate=drop_rate)
        self.conv2 = HypergraphConv(hidden_channels, out_channels,
                                     use_bn=use_bn, drop_rate=drop_rate, is_last=True)

    def forward(self, X, H):
        """Forward pass.

        Args:
            X: [n, in_features] node features.
            H: [n, m] incidence matrix (soft or hard).

        Returns:
            [n, out_channels] class logits.
        """
        X = self.conv1(X, H)
        X = self.conv2(X, H)
        return X
