"""Differentiable relaxations of the CTODS objective function.

Provides soft (differentiable) versions of:
  - density:  rho(alpha) = alpha^T A alpha / (2 * sum(alpha) + eps)
  - distance: Jaccard via product-based formulation
  - r(H):     full CTODS objective over K soft subgraphs

All operations are on PyTorch tensors with full gradient support.
"""

import torch
import torch.nn.functional as F


def soft_density(alpha, adj, eps=1e-8):
    """Differentiable density of a soft subgraph.

    density = (number of soft edges) / (soft subgraph size)
            = alpha^T A alpha / (2 * 1^T alpha + eps)

    Args:
        alpha: [n] soft membership vector in [0,1].
        adj: [n, n] adjacency matrix (sparse or dense).
        eps: Numerical stability constant.

    Returns:
        Scalar tensor: soft density value.
    """
    # Soft edge count: sum of alpha_i * alpha_j * A_ij for all edges
    if adj.is_sparse:
        Aa = torch.sparse.mm(adj, alpha.unsqueeze(1)).squeeze(1)
    else:
        Aa = torch.mv(adj, alpha)
    soft_edges = torch.dot(alpha, Aa)  # alpha^T A alpha (counts each edge twice)

    # Soft subgraph size
    soft_size = alpha.sum()

    return soft_edges / (2.0 * soft_size + eps)


def soft_jaccard_distance(alpha, beta, eps=1e-8):
    """Differentiable Jaccard distance using product-based formulation.

    intersection = <alpha, beta> = sum(alpha_i * beta_i)
    union = ||alpha||_1 + ||beta||_1 - <alpha, beta>
    d = 1 - intersection / (union + eps)

    This formulation is smooth everywhere and reduces to exact Jaccard
    when alpha, beta are binary.

    Args:
        alpha: [n] soft membership vector in [0,1].
        beta: [n] soft membership vector in [0,1].
        eps: Numerical stability constant.

    Returns:
        Scalar tensor: soft Jaccard distance in [0,1].
    """
    intersection = torch.dot(alpha, beta)
    union = alpha.sum() + beta.sum() - intersection

    return 1.0 - intersection / (union + eps)


def soft_ctods_objective(H_global, adj, lambda_param, eps=1e-8):
    """Differentiable CTODS objective: r(H) = sum(density) + lambda * sum(distance).

    Args:
        H_global: [n, K] soft assignment matrix (each column is a subgraph).
        adj: [n, n] adjacency matrix (sparse or dense).
        lambda_param: Density-diversity trade-off (scalar tensor or float).
        eps: Numerical stability constant.

    Returns:
        Scalar tensor: objective value (higher = better subgraphs).
    """
    K = H_global.shape[1]

    # Sum of densities
    total_density = torch.tensor(0.0, device=H_global.device)
    for j in range(K):
        total_density = total_density + soft_density(H_global[:, j], adj, eps)

    # Sum of pairwise distances
    total_distance = torch.tensor(0.0, device=H_global.device)
    for i in range(K - 1):
        for j in range(i + 1, K):
            total_distance = total_distance + soft_jaccard_distance(
                H_global[:, i], H_global[:, j], eps
            )

    return total_density + lambda_param * total_distance


def entropy_regularization(H_global, eps=1e-6):
    """Binary entropy regularization to encourage discrete assignments.

    L_entropy = -(1/nK) * sum(H * log(H) + (1-H) * log(1-H))

    Minimized when H_ij in {0, 1}. Maximized when H_ij = 0.5.

    Args:
        H_global: [n, K] soft assignment matrix.
        eps: Numerical stability constant.

    Returns:
        Scalar tensor: entropy loss (lower = more discrete).
    """
    H_clamped = H_global.float().clamp(min=eps, max=1.0 - eps)
    one_minus = (1.0 - H_clamped).clamp(min=eps)
    entropy = -(H_clamped * H_clamped.log() + one_minus * one_minus.log())
    return entropy.mean()


def size_regularization(H_global, min_size, max_size):
    """Soft size constraint penalty.

    Penalizes subgraphs whose soft size falls outside [min_size, max_size].

    Args:
        H_global: [n, K] soft assignment matrix.
        min_size: Minimum desired subgraph size.
        max_size: Maximum desired subgraph size.

    Returns:
        Scalar tensor: size penalty (0 when all subgraphs within bounds).
    """
    soft_sizes = H_global.sum(dim=0)  # [K]

    over = F.relu(soft_sizes - max_size) / max(max_size, 1.0)
    under = F.relu(min_size - soft_sizes) / max(min_size, 1.0)

    return (over ** 2 + under ** 2).mean()
