"""End-to-end D-CTODS model: differentiable subgraph discovery + HGNN+ classification.

Composes:
  1. Assignment network (DirectLogits or GCN-based) -> logits
  2. Gumbel-Sigmoid sampling -> soft/hard incidence matrix H_global
  3. Concatenation with fixed local 1-hop incidence -> H_full
  4. Custom HGNN+ convolution -> class predictions
  5. Joint loss: L_task + alpha * L_ctods + beta * L_reg
"""

import torch
import torch.nn as nn
import torch.nn.functional as F

from dctods.gumbel import GumbelSigmoidSampler
from dctods.hgnn_conv import DCTODS_HGNNP
from dctods.assignment_net import DirectLogits, AssignmentNetwork
from dctods.soft_objectives import (
    soft_ctods_objective,
    entropy_regularization,
    size_regularization,
)


class DCTODSModel(nn.Module):
    """D-CTODS: Differentiable CTODS with joint structure + task learning.

    Args:
        n_nodes: Number of nodes in the graph.
        n_features: Node feature dimension.
        n_classes: Number of output classes.
        n_subgraphs: Number of global subgraphs (K).
        hidden_channels: Hidden dimension for HGNN+.
        init_logits: [n, K] initial logits from CTODS (optional).
        sparsity_mask: [n, K] boolean mask (optional).
        H_local: [n, n_local] fixed local incidence matrix (optional).
        adj: [n, n] adjacency matrix for structure loss (sparse or dense).
        assignment_mode: 'direct' or 'gcn'.
        alpha: Weight for CTODS structure loss.
        beta: Weight for regularization loss.
        lambda_init: Initial lambda for density-diversity trade-off.
        min_size: Min subgraph size for size regularization.
        max_size: Max subgraph size for size regularization.
        tau_start: Initial Gumbel-Sigmoid temperature.
        tau_min: Minimum temperature.
        anneal_rate: Temperature annealing rate.
        drop_rate: Dropout rate.
    """

    def __init__(
        self,
        n_nodes,
        n_features,
        n_classes,
        n_subgraphs,
        hidden_channels=16,
        init_logits=None,
        sparsity_mask=None,
        H_local=None,
        adj=None,
        assignment_mode='direct',
        alpha=1.0,
        beta=0.1,
        lambda_init=3.0,
        min_size=80,
        max_size=600,
        tau_start=2.0,
        tau_min=0.5,
        anneal_rate=3e-3,
        drop_rate=0.5,
    ):
        super().__init__()

        # Assignment network
        if assignment_mode == 'direct':
            self.assignment = DirectLogits(n_nodes, n_subgraphs, init_logits)
        elif assignment_mode == 'gcn':
            self.assignment = AssignmentNetwork(
                n_features, hidden_channels, n_subgraphs,
                init_logits=init_logits, drop_rate=0.3,
            )
        else:
            raise ValueError(f"Unknown assignment_mode: {assignment_mode}")

        self.assignment_mode = assignment_mode

        # Gumbel-Sigmoid sampler
        self.sampler = GumbelSigmoidSampler(tau_start, tau_min, anneal_rate)

        # HGNN+ classifier
        n_hyperedges = n_subgraphs
        if H_local is not None:
            n_hyperedges += H_local.shape[1]
        self.hgnn = DCTODS_HGNNP(
            n_features, hidden_channels, n_classes,
            use_bn=False, drop_rate=drop_rate,
        )

        # Learnable lambda
        # Initialize so that softplus(lambda_raw) = lambda_init
        lambda_raw_init = torch.log(torch.tensor(max(lambda_init, 1e-4)).exp() - 1)
        self.lambda_raw = nn.Parameter(lambda_raw_init.detach().clone())

        # Fixed components (registered as buffers so they move with .to(device))
        if sparsity_mask is not None:
            self.register_buffer('sparsity_mask', sparsity_mask)
        else:
            self.sparsity_mask = None

        if H_local is not None:
            if H_local.is_sparse:
                H_local = H_local.to_dense()
            self.register_buffer('H_local', H_local)
        else:
            self.H_local = None

        if adj is not None:
            self.register_buffer('adj', adj if not adj.is_sparse else adj.to_dense())
        else:
            self.adj = None

        # Loss weights
        self.alpha = alpha
        self.beta = beta
        self.min_size = min_size
        self.max_size = max_size

    @property
    def lambda_param(self):
        return F.softplus(self.lambda_raw)

    def forward(self, X, adj=None):
        """Forward pass: assignment -> sampling -> HGNN+ -> predictions.

        Args:
            X: [n, f] node features.
            adj: [n, n] adjacency matrix (used by GCN assignment, optional).

        Returns:
            logits: [n, n_classes] class predictions.
            H_global: [n, K] sampled global incidence matrix (for loss computation).
        """
        # 1. Get assignment logits
        if self.assignment_mode == 'gcn':
            if adj is None:
                adj = self.adj
            pi = self.assignment(X, adj)
        else:
            pi = self.assignment()

        # 2. Apply sparsity mask
        if self.sparsity_mask is not None:
            pi = pi.masked_fill(~self.sparsity_mask, -1e9)

        # 3. Gumbel-Sigmoid sampling
        H_global = self.sampler(pi)

        # 4. Build full incidence matrix: [H_local | H_global]
        if self.H_local is not None:
            H_full = torch.cat([self.H_local, H_global], dim=1)
        else:
            H_full = H_global

        # 5. HGNN+ forward
        logits = self.hgnn(X, H_full)

        return logits, H_global

    def compute_loss(self, logits, H_global, labels, train_mask):
        """Compute the joint loss.

        L = L_task + alpha * L_ctods + beta * L_reg

        Args:
            logits: [n, n_classes] class predictions.
            H_global: [n, K] sampled global incidence matrix.
            labels: [n] ground truth labels.
            train_mask: [n] boolean mask for training nodes.

        Returns:
            total_loss: Scalar loss.
            loss_dict: Dictionary of individual loss components.
        """
        # Task loss
        L_task = F.cross_entropy(logits[train_mask], labels[train_mask])

        # Structure loss (CTODS objective, negated because we maximize r(H))
        L_ctods = torch.tensor(0.0, device=logits.device)
        if self.alpha > 0 and self.adj is not None:
            ctods_val = soft_ctods_objective(H_global, self.adj, self.lambda_param)
            L_ctods = -ctods_val

        # Regularization
        L_entropy = entropy_regularization(H_global) if self.beta > 0 else torch.tensor(0.0)
        L_size = size_regularization(H_global, self.min_size, self.max_size) if self.beta > 0 else torch.tensor(0.0)
        L_reg = L_entropy + L_size

        total_loss = L_task + self.alpha * L_ctods + self.beta * L_reg

        return total_loss, {
            'task': L_task.item(),
            'ctods': L_ctods.item(),
            'entropy': L_entropy.item() if isinstance(L_entropy, torch.Tensor) else L_entropy,
            'size': L_size.item() if isinstance(L_size, torch.Tensor) else L_size,
            'lambda': self.lambda_param.item(),
            'tau': self.sampler.tau,
            'total': total_loss.item(),
        }

    def anneal_temperature(self):
        """Call once per epoch to anneal Gumbel-Sigmoid temperature."""
        self.sampler.step()

    def get_hard_subgraphs(self):
        """Extract final hard subgraph assignments (for interpretability).

        Returns:
            List of sets of node indices, one per subgraph.
        """
        with torch.no_grad():
            if self.assignment_mode == 'gcn':
                pi = self.assignment(None, self.adj)
            else:
                pi = self.assignment()

            if self.sparsity_mask is not None:
                pi = pi.masked_fill(~self.sparsity_mask, -1e9)

            H_hard = (torch.sigmoid(pi) > 0.5).float()

            subgraphs = []
            for j in range(H_hard.shape[1]):
                nodes = torch.where(H_hard[:, j] > 0.5)[0].cpu().tolist()
                subgraphs.append(set(nodes))
            return subgraphs
