"""Unit tests for all D-CTODS modules.

Tests:
  1. Gumbel-Sigmoid: sampling, temperature annealing, straight-through
  2. Soft objectives: density, distance, CTODS objective, regularizations
  3. HGNN+ convolution: shape correctness, gradient flow
  4. Assignment networks: DirectLogits and GCN-based
  5. CTODS initialization: logits and sparsity mask
  6. End-to-end model: forward pass, loss computation, gradient flow
"""

import pytest
import torch
import torch.nn as nn
import networkx as nx

from dctods.gumbel import gumbel_sigmoid, GumbelSigmoidSampler
from dctods.soft_objectives import (
    soft_density,
    soft_jaccard_distance,
    soft_ctods_objective,
    entropy_regularization,
    size_regularization,
)
from dctods.hgnn_conv import HypergraphConv, DCTODS_HGNNP
from dctods.assignment_net import DirectLogits, AssignmentNetwork
from dctods.init_from_ctods import (
    ctods_to_logits,
    compute_sparsity_mask,
    build_local_incidence,
    build_sparse_local_incidence,
)
from dctods.dctods_model import DCTODSModel


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def small_graph():
    """A small graph for testing: 10 nodes, ~15 edges."""
    G = nx.karate_club_graph()
    return G


@pytest.fixture
def tiny_graph():
    """A tiny 6-node graph for precise testing."""
    G = nx.Graph()
    G.add_edges_from([(0,1), (1,2), (2,3), (3,4), (4,5), (0,2), (3,5)])
    return G


@pytest.fixture
def adj_matrix(tiny_graph):
    """Dense adjacency matrix for tiny_graph."""
    n = tiny_graph.number_of_nodes()
    adj = torch.zeros(n, n)
    for u, v in tiny_graph.edges():
        adj[u, v] = 1.0
        adj[v, u] = 1.0
    return adj


@pytest.fixture
def sparse_adj(adj_matrix):
    """Sparse adjacency matrix."""
    return adj_matrix.to_sparse()


# ============================================================
# Test Gumbel-Sigmoid
# ============================================================

class TestGumbelSigmoid:
    def test_output_shape(self):
        logits = torch.randn(10, 5)
        out = gumbel_sigmoid(logits, tau=1.0, hard=True)
        assert out.shape == (10, 5)

    def test_hard_binary(self):
        logits = torch.randn(100, 10)
        out = gumbel_sigmoid(logits, tau=1.0, hard=True)
        assert torch.all((out == 0.0) | (out == 1.0))

    def test_soft_continuous(self):
        logits = torch.randn(100, 10)
        out = gumbel_sigmoid(logits, tau=1.0, hard=False)
        assert torch.all(out >= 0.0) and torch.all(out <= 1.0)
        # Should not be all 0 or all 1
        assert not torch.all(out == 0.0) and not torch.all(out == 1.0)

    def test_gradient_flows_through_hard(self):
        logits = torch.randn(10, 5, requires_grad=True)
        out = gumbel_sigmoid(logits, tau=1.0, hard=True)
        loss = out.sum()
        loss.backward()
        assert logits.grad is not None
        assert not torch.all(logits.grad == 0.0)

    def test_low_temperature_more_discrete(self):
        torch.manual_seed(42)
        logits = torch.zeros(1000)  # 50% probability
        samples_high_tau = gumbel_sigmoid(logits, tau=5.0, hard=False)
        torch.manual_seed(42)
        samples_low_tau = gumbel_sigmoid(logits, tau=0.1, hard=False)
        # Low tau should be more extreme (closer to 0 or 1)
        high_entropy = -samples_high_tau * torch.log(samples_high_tau.clamp(1e-8))
        low_entropy = -samples_low_tau * torch.log(samples_low_tau.clamp(1e-8))
        assert low_entropy.mean() < high_entropy.mean()


class TestGumbelSigmoidSampler:
    def test_temperature_annealing(self):
        sampler = GumbelSigmoidSampler(tau_start=2.0, tau_min=0.5, anneal_rate=0.1)
        tau_0 = sampler.tau
        sampler.step()
        tau_1 = sampler.tau
        assert tau_1 < tau_0

    def test_min_temperature(self):
        sampler = GumbelSigmoidSampler(tau_start=2.0, tau_min=0.5, anneal_rate=1.0)
        for _ in range(1000):
            sampler.step()
        assert sampler.tau == 0.5

    def test_eval_deterministic(self):
        sampler = GumbelSigmoidSampler()
        sampler.eval()
        logits = torch.randn(10, 5)
        out1 = sampler(logits)
        out2 = sampler(logits)
        assert torch.equal(out1, out2)

    def test_reset(self):
        sampler = GumbelSigmoidSampler(tau_start=2.0)
        for _ in range(100):
            sampler.step()
        sampler.reset()
        assert sampler.tau == 2.0


# ============================================================
# Test Soft Objectives
# ============================================================

class TestSoftDensity:
    def test_binary_matches_discrete(self, adj_matrix):
        """When alpha is binary, soft density should match discrete density."""
        # Select nodes 0,1,2 (they form edges 0-1, 1-2, 0-2 = 3 edges)
        alpha = torch.tensor([1., 1., 1., 0., 0., 0.])
        density = soft_density(alpha, adj_matrix)
        # Edges among {0,1,2}: (0,1), (1,2), (0,2) = 3 edges
        # Density = 3/3 = 1.0
        assert abs(density.item() - 1.0) < 0.01

    def test_gradient_exists(self, adj_matrix):
        alpha = torch.tensor([0.5, 0.5, 0.5, 0.1, 0.1, 0.1], requires_grad=True)
        d = soft_density(alpha, adj_matrix)
        d.backward()
        assert alpha.grad is not None

    def test_empty_subgraph(self, adj_matrix):
        alpha = torch.zeros(6)
        d = soft_density(alpha, adj_matrix)
        assert d.item() == pytest.approx(0.0, abs=1e-5)

    def test_sparse_adj(self, adj_matrix):
        alpha = torch.tensor([1., 1., 1., 0., 0., 0.])
        dense_d = soft_density(alpha, adj_matrix)
        sparse_d = soft_density(alpha, adj_matrix.to_sparse())
        assert abs(dense_d.item() - sparse_d.item()) < 1e-5


class TestSoftJaccardDistance:
    def test_identical_sets(self):
        a = torch.tensor([1., 1., 0., 0.])
        d = soft_jaccard_distance(a, a)
        assert d.item() == pytest.approx(0.0, abs=1e-6)

    def test_disjoint_sets(self):
        a = torch.tensor([1., 1., 0., 0.])
        b = torch.tensor([0., 0., 1., 1.])
        d = soft_jaccard_distance(a, b)
        assert d.item() == pytest.approx(1.0, abs=1e-6)

    def test_partial_overlap(self):
        a = torch.tensor([1., 1., 1., 0.])
        b = torch.tensor([0., 1., 1., 1.])
        d = soft_jaccard_distance(a, b)
        # intersection = {1,2} = 2, union = {0,1,2,3} = 4
        # Jaccard distance = 1 - 2/4 = 0.5
        assert d.item() == pytest.approx(0.5, abs=1e-6)

    def test_symmetry(self):
        a = torch.tensor([0.8, 0.2, 0.5, 0.1])
        b = torch.tensor([0.3, 0.9, 0.1, 0.6])
        assert soft_jaccard_distance(a, b).item() == pytest.approx(
            soft_jaccard_distance(b, a).item(), abs=1e-6)

    def test_gradient_flows(self):
        a = torch.tensor([0.5, 0.5, 0.5], requires_grad=True)
        b = torch.tensor([0.3, 0.7, 0.1])
        d = soft_jaccard_distance(a, b)
        d.backward()
        assert a.grad is not None


class TestSoftCTODSObjective:
    def test_output_positive(self, adj_matrix):
        H = torch.rand(6, 3)
        obj = soft_ctods_objective(H, adj_matrix, lambda_param=1.0)
        # Objective should be positive (density > 0, distance > 0)
        assert obj.item() > 0

    def test_lambda_effect(self, adj_matrix):
        H = torch.rand(6, 3)
        obj_low = soft_ctods_objective(H, adj_matrix, lambda_param=0.1)
        obj_high = soft_ctods_objective(H, adj_matrix, lambda_param=10.0)
        # Higher lambda should increase distance contribution
        assert obj_high.item() > obj_low.item()

    def test_gradient_flows(self, adj_matrix):
        H = torch.rand(6, 3, requires_grad=True)
        lambda_p = torch.tensor(1.0, requires_grad=True)
        obj = soft_ctods_objective(H, adj_matrix, lambda_p)
        obj.backward()
        assert H.grad is not None
        assert lambda_p.grad is not None


class TestRegularizations:
    def test_entropy_min_at_binary(self):
        H_binary = torch.tensor([[1., 0.], [0., 1.], [1., 0.]])
        H_soft = torch.tensor([[0.5, 0.5], [0.5, 0.5], [0.5, 0.5]])
        e_binary = entropy_regularization(H_binary)
        e_soft = entropy_regularization(H_soft)
        # Binary should have lower entropy than uniform
        assert e_binary.item() < e_soft.item()

    def test_size_zero_when_in_bounds(self):
        H = torch.tensor([[1., 1.], [1., 0.], [0., 1.]])
        # Soft sizes: [2, 2], bounds [1, 3]
        s = size_regularization(H, min_size=1, max_size=3)
        assert s.item() == pytest.approx(0.0, abs=1e-6)

    def test_size_penalty_when_out_of_bounds(self):
        H = torch.ones(10, 2)  # Soft sizes: [10, 10]
        s = size_regularization(H, min_size=1, max_size=5)
        assert s.item() > 0


# ============================================================
# Test HGNN+ Convolution
# ============================================================

class TestHypergraphConv:
    def test_output_shape(self):
        conv = HypergraphConv(8, 4)
        X = torch.randn(10, 8)
        H = torch.rand(10, 5)
        out = conv(X, H)
        assert out.shape == (10, 4)

    def test_gradient_through_H(self):
        conv = HypergraphConv(8, 4)
        X = torch.randn(10, 8)
        H = torch.rand(10, 5, requires_grad=True)
        out = conv(X, H)
        loss = out.sum()
        loss.backward()
        assert H.grad is not None
        assert not torch.all(H.grad == 0.0)

    def test_last_layer_no_relu(self):
        conv = HypergraphConv(8, 4, is_last=True)
        X = torch.randn(10, 8)
        H = torch.rand(10, 5)
        out = conv(X, H)
        # Output can have negative values (no ReLU)
        # Just check it runs without error
        assert out.shape == (10, 4)


class TestDCTODS_HGNNP:
    def test_forward(self):
        model = DCTODS_HGNNP(16, 8, 3)
        X = torch.randn(20, 16)
        H = torch.rand(20, 10)
        out = model(X, H)
        assert out.shape == (20, 3)

    def test_gradient_through_H(self):
        model = DCTODS_HGNNP(16, 8, 3)
        X = torch.randn(20, 16)
        H = torch.rand(20, 10, requires_grad=True)
        out = model(X, H)
        loss = out.sum()
        loss.backward()
        assert H.grad is not None


# ============================================================
# Test Assignment Networks
# ============================================================

class TestDirectLogits:
    def test_with_init(self):
        init = torch.randn(10, 3)
        net = DirectLogits(10, 3, init_logits=init)
        out = net()
        # Initially delta=0, so output should equal init
        assert torch.allclose(out, init)

    def test_without_init(self):
        net = DirectLogits(10, 3)
        out = net()
        assert out.shape == (10, 3)
        # Initialized to zeros
        assert torch.allclose(out, torch.zeros(10, 3))

    def test_gradient_flows(self):
        net = DirectLogits(10, 3)
        out = net()
        loss = out.sum()
        loss.backward()
        assert net.delta.grad is not None


class TestAssignmentNetwork:
    def test_output_shape(self):
        net = AssignmentNetwork(16, 8, 3)
        X = torch.randn(10, 16)
        adj = torch.eye(10)
        out = net(X, adj)
        assert out.shape == (10, 3)

    def test_gradient_flows(self):
        net = AssignmentNetwork(16, 8, 3)
        X = torch.randn(10, 16)
        adj = torch.eye(10)
        out = net(X, adj)
        loss = out.sum()
        loss.backward()
        assert net.W1.weight.grad is not None
        assert net.W2.weight.grad is not None

    def test_with_sparse_adj(self):
        net = AssignmentNetwork(16, 8, 3)
        X = torch.randn(10, 16)
        adj = torch.eye(10).to_sparse()
        out = net(X, adj)
        assert out.shape == (10, 3)


# ============================================================
# Test CTODS Initialization
# ============================================================

class TestCTODSInit:
    def test_logits_shape(self, tiny_graph):
        # Create fake subgraphs
        sg1 = tiny_graph.subgraph([0, 1, 2]).copy()
        sg2 = tiny_graph.subgraph([3, 4, 5]).copy()
        logits = ctods_to_logits(tiny_graph, [sg1, sg2], sigma=2.0)
        assert logits.shape == (6, 2)

    def test_inside_nodes_highest(self, tiny_graph):
        sg1 = tiny_graph.subgraph([0, 1, 2]).copy()
        sg2 = tiny_graph.subgraph([3, 4, 5]).copy()
        logits = ctods_to_logits(tiny_graph, [sg1, sg2], sigma=2.0)
        # Nodes inside subgraph 0 should have logit 0 (highest)
        assert logits[0, 0].item() == 0.0
        assert logits[1, 0].item() == 0.0
        assert logits[2, 0].item() == 0.0
        # Distant nodes should have negative logits
        assert logits[5, 0].item() < 0.0

    def test_sparsity_mask_shape(self, tiny_graph):
        sg1 = tiny_graph.subgraph([0, 1, 2]).copy()
        sg2 = tiny_graph.subgraph([3, 4, 5]).copy()
        mask = compute_sparsity_mask(tiny_graph, [sg1, sg2], max_hops=2)
        assert mask.shape == (6, 2)
        assert mask.dtype == torch.bool

    def test_sparsity_mask_includes_subgraph_nodes(self, tiny_graph):
        sg1 = tiny_graph.subgraph([0, 1, 2]).copy()
        mask = compute_sparsity_mask(tiny_graph, [sg1], max_hops=1)
        # Nodes 0,1,2 should be in mask for subgraph 0
        assert mask[0, 0].item() is True
        assert mask[1, 0].item() is True
        assert mask[2, 0].item() is True

    def test_local_incidence(self, tiny_graph):
        H = build_local_incidence(tiny_graph, 6)
        assert H.shape == (6, 6)
        # Diagonal should be 1 (self-loop)
        for i in range(6):
            assert H[i, i].item() == 1.0
        # Edge (0,1) means H[0,1]=1 and H[1,0]=1
        assert H[0, 1].item() == 1.0
        assert H[1, 0].item() == 1.0

    def test_sparse_local_incidence(self, tiny_graph):
        H_dense = build_local_incidence(tiny_graph, 6)
        H_sparse = build_sparse_local_incidence(tiny_graph, 6)
        assert torch.allclose(H_dense, H_sparse.to_dense())


# ============================================================
# Test End-to-End Model
# ============================================================

class TestDCTODSModel:
    def test_forward_shape(self):
        model = DCTODSModel(
            n_nodes=20, n_features=16, n_classes=3, n_subgraphs=4,
            hidden_channels=8,
        )
        X = torch.randn(20, 16)
        model.train()
        logits, H_global = model(X)
        assert logits.shape == (20, 3)
        assert H_global.shape == (20, 4)

    def test_forward_with_local(self):
        H_local = torch.rand(20, 20)
        model = DCTODSModel(
            n_nodes=20, n_features=16, n_classes=3, n_subgraphs=4,
            hidden_channels=8, H_local=H_local,
        )
        X = torch.randn(20, 16)
        model.train()
        logits, H_global = model(X)
        assert logits.shape == (20, 3)

    def test_loss_computation(self):
        adj = torch.eye(20)
        model = DCTODSModel(
            n_nodes=20, n_features=16, n_classes=3, n_subgraphs=4,
            hidden_channels=8, adj=adj,
        )
        X = torch.randn(20, 16)
        labels = torch.randint(0, 3, (20,))
        mask = torch.zeros(20, dtype=torch.bool)
        mask[:10] = True

        model.train()
        logits, H_global = model(X)
        total_loss, loss_dict = model.compute_loss(logits, H_global, labels, mask)

        assert total_loss.requires_grad
        assert 'task' in loss_dict
        assert 'ctods' in loss_dict
        assert 'lambda' in loss_dict
        assert 'tau' in loss_dict

    def test_gradient_flows_to_all_params(self):
        adj = torch.eye(20)
        model = DCTODSModel(
            n_nodes=20, n_features=16, n_classes=3, n_subgraphs=4,
            hidden_channels=8, adj=adj,
        )
        X = torch.randn(20, 16)
        labels = torch.randint(0, 3, (20,))
        mask = torch.zeros(20, dtype=torch.bool)
        mask[:10] = True

        model.train()
        logits, H_global = model(X)
        total_loss, _ = model.compute_loss(logits, H_global, labels, mask)
        total_loss.backward()

        # Check gradients exist for key parameters
        assert model.assignment.delta.grad is not None
        assert model.lambda_raw.grad is not None
        assert model.hgnn.conv1.theta.weight.grad is not None
        assert model.hgnn.conv2.theta.weight.grad is not None

    def test_learnable_lambda(self):
        model = DCTODSModel(
            n_nodes=10, n_features=8, n_classes=2, n_subgraphs=3,
            lambda_init=3.0,
        )
        # Lambda should start near 3.0
        assert abs(model.lambda_param.item() - 3.0) < 0.1

    def test_get_hard_subgraphs(self):
        model = DCTODSModel(
            n_nodes=10, n_features=8, n_classes=2, n_subgraphs=3,
        )
        sgs = model.get_hard_subgraphs()
        assert len(sgs) == 3
        assert all(isinstance(sg, set) for sg in sgs)

    def test_with_ctods_init(self, tiny_graph, adj_matrix):
        sg1 = tiny_graph.subgraph([0, 1, 2]).copy()
        sg2 = tiny_graph.subgraph([3, 4, 5]).copy()
        init_logits = ctods_to_logits(tiny_graph, [sg1, sg2], sigma=2.0)
        mask = compute_sparsity_mask(tiny_graph, [sg1, sg2], max_hops=3)

        model = DCTODSModel(
            n_nodes=6, n_features=4, n_classes=2, n_subgraphs=2,
            hidden_channels=4,
            init_logits=init_logits,
            sparsity_mask=mask,
            adj=adj_matrix,
        )
        X = torch.randn(6, 4)
        model.train()
        logits, H_global = model(X)
        assert logits.shape == (6, 2)

    def test_temperature_annealing_through_training(self):
        model = DCTODSModel(
            n_nodes=10, n_features=8, n_classes=2, n_subgraphs=3,
            tau_start=2.0, tau_min=0.5, anneal_rate=0.1,
        )
        tau_before = model.sampler.tau
        model.anneal_temperature()
        tau_after = model.sampler.tau
        assert tau_after < tau_before


# ============================================================
# Integration test
# ============================================================

class TestIntegration:
    def test_training_loop(self):
        """Test a mini training loop converges (loss decreases)."""
        torch.manual_seed(42)
        n, f, c, K = 30, 8, 3, 3

        # Create a simple graph
        G = nx.barabasi_albert_graph(n, 3, seed=42)
        adj = torch.zeros(n, n)
        for u, v in G.edges():
            adj[u, v] = 1.0
            adj[v, u] = 1.0

        X = torch.randn(n, f)
        labels = torch.randint(0, c, (n,))
        mask = torch.zeros(n, dtype=torch.bool)
        mask[:15] = True

        model = DCTODSModel(
            n_nodes=n, n_features=f, n_classes=c, n_subgraphs=K,
            hidden_channels=8, adj=adj, alpha=0.5, beta=0.1,
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.01)

        losses = []
        model.train()
        for epoch in range(50):
            optimizer.zero_grad()
            logits, H_global = model(X)
            loss, _ = model.compute_loss(logits, H_global, labels, mask)
            loss.backward()
            optimizer.step()
            model.anneal_temperature()
            losses.append(loss.item())

        # Loss should decrease over training
        assert losses[-1] < losses[0], f"Loss did not decrease: {losses[0]:.4f} -> {losses[-1]:.4f}"

    def test_eval_produces_predictions(self):
        """Test model produces valid predictions in eval mode."""
        torch.manual_seed(42)
        n, f, c, K = 20, 8, 3, 2

        model = DCTODSModel(
            n_nodes=n, n_features=f, n_classes=c, n_subgraphs=K,
            hidden_channels=8,
        )
        X = torch.randn(n, f)

        model.eval()
        logits, H_global = model(X)

        # Predictions should be valid class indices
        preds = logits.argmax(dim=1)
        assert preds.shape == (n,)
        assert torch.all(preds >= 0) and torch.all(preds < c)

        # In eval mode, H_global should be binary
        assert torch.all((H_global == 0.0) | (H_global == 1.0))
