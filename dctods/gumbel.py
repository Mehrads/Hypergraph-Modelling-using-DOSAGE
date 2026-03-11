"""Gumbel-Sigmoid sampling for differentiable binary subgraph membership.

Uses the Binary Concrete / Gumbel-Sigmoid distribution to sample
binary node-to-subgraph assignments while maintaining differentiability
via the straight-through estimator.

Each node gets K independent Bernoulli decisions (one per subgraph),
allowing overlapping subgraph membership.
"""

import torch
import torch.nn as nn
import math


def gumbel_sigmoid(logits, tau=1.0, hard=True):
    """Sample from the Gumbel-Sigmoid distribution with optional straight-through.

    For each logit, samples a binary decision:
      - Forward: hard threshold at 0.5 (if hard=True)
      - Backward: gradients flow through the soft sigmoid

    Args:
        logits: Tensor of any shape, the unnormalized log-probabilities.
        tau: Temperature parameter. Lower = more discrete.
        hard: If True, use straight-through estimator (hard forward, soft backward).

    Returns:
        Tensor of same shape as logits, values in {0,1} if hard, (0,1) if soft.
    """
    # Sample Gumbel noise: g = -log(-log(u)), u ~ Uniform(0,1)
    u = torch.rand_like(logits).clamp(1e-8, 1 - 1e-8)
    gumbel_noise = -torch.log(-torch.log(u))

    # Gumbel-Sigmoid: sigmoid((logit + noise) / tau)
    y_soft = torch.sigmoid((logits + gumbel_noise) / tau)

    if hard:
        # Straight-through: hard in forward, soft gradient in backward
        y_hard = (y_soft > 0.5).float()
        return y_hard - y_soft.detach() + y_soft
    else:
        return y_soft


class GumbelSigmoidSampler(nn.Module):
    """Manages Gumbel-Sigmoid sampling with temperature annealing.

    Temperature schedule: tau(t) = max(tau_min, tau_start * exp(-r * t))

    Args:
        tau_start: Initial temperature (default: 2.0, soft).
        tau_min: Minimum temperature (default: 0.5).
        anneal_rate: Exponential decay rate (default: 3e-3).
    """

    def __init__(self, tau_start=2.0, tau_min=0.5, anneal_rate=3e-3):
        super().__init__()
        self.tau_start = tau_start
        self.tau_min = tau_min
        self.anneal_rate = anneal_rate
        self._step = 0

    @property
    def tau(self):
        return max(self.tau_min, self.tau_start * math.exp(-self.anneal_rate * self._step))

    def step(self):
        """Call once per epoch to anneal temperature."""
        self._step += 1

    def forward(self, logits, hard=True):
        """Sample using current temperature.

        Args:
            logits: [n, K] assignment logits.
            hard: Use straight-through estimator.

        Returns:
            [n, K] sampled assignments.
        """
        if self.training:
            return gumbel_sigmoid(logits, tau=self.tau, hard=hard)
        else:
            # Deterministic at inference
            return (torch.sigmoid(logits) > 0.5).float()

    def reset(self):
        self._step = 0
