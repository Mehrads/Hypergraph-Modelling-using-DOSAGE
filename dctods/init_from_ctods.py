"""Convert hard CTODS subgraphs to soft assignment logits for D-CTODS initialization.

Provides distance-based soft initialization: nodes inside a subgraph get high
logits, nearby nodes get moderate logits, distant nodes get very negative logits.
Also computes sparsity masks to restrict which nodes can join which subgraphs.
"""

import torch
import networkx as nx
from collections import deque


def ctods_to_logits(G, subgraphs, sigma=2.0):
    """Convert hard CTODS subgraphs to soft distance-based logits.

    For each node i and subgraph j:
      d_ij = shortest path distance from i to nearest node in S_j
      logit[i,j] = -d_ij / sigma

    Nodes inside the subgraph get logit = 0 (highest).
    Nearby nodes get moderate logits. Distant nodes get very negative logits.

    Args:
        G: NetworkX graph.
        subgraphs: List of NetworkX subgraph objects from CTODS.
        sigma: Temperature for distance-to-logit conversion.

    Returns:
        [n, K] tensor of initial logits.
    """
    n = G.number_of_nodes()
    K = len(subgraphs)
    node_list = sorted(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    logits = torch.full((n, K), -10.0)  # Default: very negative

    for j, sg in enumerate(subgraphs):
        sg_nodes = set(sg.nodes())
        # Multi-source BFS from subgraph nodes
        visited = {}
        queue = deque()
        for node in sg_nodes:
            idx = node_to_idx[node]
            visited[node] = 0
            logits[idx, j] = 0.0  # Inside subgraph
            queue.append((node, 0))

        while queue:
            node, dist = queue.popleft()
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    new_dist = dist + 1
                    visited[neighbor] = new_dist
                    idx = node_to_idx[neighbor]
                    logits[idx, j] = -new_dist / sigma
                    queue.append((neighbor, new_dist))

    return logits


def compute_sparsity_mask(G, subgraphs, max_hops=5):
    """Compute sparsity mask: only allow nodes within max_hops of a subgraph.

    mask[i,j] = 1 if node i is within max_hops of subgraph j.
    This bounds memory to O(K * avg_neighborhood) instead of O(n*K).

    Args:
        G: NetworkX graph.
        subgraphs: List of NetworkX subgraph objects.
        max_hops: Maximum distance for inclusion.

    Returns:
        [n, K] boolean tensor mask.
    """
    n = G.number_of_nodes()
    K = len(subgraphs)
    node_list = sorted(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    mask = torch.zeros(n, K, dtype=torch.bool)

    for j, sg in enumerate(subgraphs):
        sg_nodes = set(sg.nodes())
        visited = set(sg_nodes)
        queue = deque([(node, 0) for node in sg_nodes])

        # Mark all subgraph nodes
        for node in sg_nodes:
            mask[node_to_idx[node], j] = True

        while queue:
            node, dist = queue.popleft()
            if dist >= max_hops:
                continue
            for neighbor in G.neighbors(node):
                if neighbor not in visited:
                    visited.add(neighbor)
                    mask[node_to_idx[neighbor], j] = True
                    queue.append((neighbor, new_dist := dist + 1))

    return mask


def build_local_incidence(G, n_nodes):
    """Build the fixed local 1-hop incidence matrix.

    Each node's 1-hop neighborhood (including itself) forms a hyperedge.
    Returns a dense [n, n] matrix (each column = one local hyperedge).

    Args:
        G: NetworkX graph.
        n_nodes: Number of nodes.

    Returns:
        [n, n] tensor where H_local[i, j] = 1 if node i is in node j's neighborhood.
    """
    node_list = sorted(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    H_local = torch.zeros(n_nodes, n_nodes)
    for node in node_list:
        j = node_to_idx[node]
        H_local[j, j] = 1.0  # Self
        for neighbor in G.neighbors(node):
            i = node_to_idx[neighbor]
            H_local[i, j] = 1.0

    return H_local


def build_sparse_local_incidence(G, n_nodes):
    """Build the fixed local 1-hop incidence matrix in sparse format.

    More memory-efficient than dense for large graphs.

    Args:
        G: NetworkX graph.
        n_nodes: Number of nodes.

    Returns:
        [n, n] sparse tensor.
    """
    node_list = sorted(G.nodes())
    node_to_idx = {node: idx for idx, node in enumerate(node_list)}

    rows, cols = [], []
    for node in node_list:
        j = node_to_idx[node]
        rows.append(j)
        cols.append(j)
        for neighbor in G.neighbors(node):
            i = node_to_idx[neighbor]
            rows.append(i)
            cols.append(j)

    indices = torch.tensor([rows, cols], dtype=torch.long)
    values = torch.ones(len(rows))
    H_local = torch.sparse_coo_tensor(indices, values, size=(n_nodes, n_nodes))
    return H_local.coalesce()
