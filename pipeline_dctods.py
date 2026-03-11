"""D-CTODS evaluation pipeline.

End-to-end pipeline that:
1. Loads a Planetoid dataset
2. Runs CTODS to get initial hard subgraphs (warm start)
3. Converts to soft logits + sparsity mask
4. Trains D-CTODS model jointly (structure + classification)
5. Compares against baselines (GCN, HGNN+, fixed CTODS-HGNN+)

Usage:
    python pipeline_dctods.py --dataset Cora
    python pipeline_dctods.py --dataset Cora --assignment gcn --alpha 0.5
    python pipeline_dctods.py --ablation  # Run full ablation study
"""

import argparse
import time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import networkx as nx
from torch_geometric.datasets import Planetoid
from torch_geometric.utils import to_networkx
from sklearn.metrics import accuracy_score, f1_score

from subgraphs.top_k import top_k_overlapping_densest_subgraphs
from dctods.dctods_model import DCTODSModel
from dctods.init_from_ctods import (
    ctods_to_logits,
    compute_sparsity_mask,
    build_local_incidence,
    build_sparse_local_incidence,
)


def build_adjacency_matrix(data, sparse=True):
    """Build adjacency matrix from PyG data.

    Args:
        data: PyTorch Geometric data object.
        sparse: If True, return sparse tensor.

    Returns:
        [n, n] adjacency matrix (sparse or dense).
    """
    edge_index = data.edge_index
    n = data.num_nodes
    values = torch.ones(edge_index.shape[1])

    adj = torch.sparse_coo_tensor(edge_index, values, size=(n, n))
    adj = adj.coalesce()

    if not sparse:
        adj = adj.to_dense()
    return adj


def train_dctods(model, data, adj, epochs=300, lr=0.01, lr_structure=0.001,
                 weight_decay=5e-4, log_interval=50):
    """Train D-CTODS model with joint optimization.

    Uses separate learning rates for HGNN+ parameters and structure parameters.

    Args:
        model: DCTODSModel instance.
        data: PyG data object.
        adj: Adjacency matrix.
        epochs: Number of training epochs.
        lr: Learning rate for HGNN+ parameters.
        lr_structure: Learning rate for assignment network + lambda.
        weight_decay: L2 regularization.
        log_interval: Print loss every N epochs.

    Returns:
        dict: Training history.
    """
    # Separate parameter groups
    structure_params = []
    hgnn_params = []
    for name, param in model.named_parameters():
        if 'assignment' in name or 'lambda_raw' in name:
            structure_params.append(param)
        else:
            hgnn_params.append(param)

    optimizer = torch.optim.Adam([
        {'params': hgnn_params, 'lr': lr, 'weight_decay': weight_decay},
        {'params': structure_params, 'lr': lr_structure, 'weight_decay': 0.0},
    ])

    history = {'task': [], 'ctods': [], 'total': [], 'lambda': [], 'tau': []}

    model.train()
    for epoch in range(epochs):
        optimizer.zero_grad()

        logits, H_global = model(data.x, adj)
        total_loss, loss_dict = model.compute_loss(
            logits, H_global, data.y, data.train_mask
        )

        total_loss.backward()
        optimizer.step()
        model.anneal_temperature()

        # Record history
        for key in history:
            if key in loss_dict:
                history[key].append(loss_dict[key])

        if (epoch + 1) % log_interval == 0:
            print(f"  Epoch {epoch+1}/{epochs}: "
                  f"loss={loss_dict['total']:.4f} "
                  f"(task={loss_dict['task']:.4f}, "
                  f"ctods={loss_dict['ctods']:.4f}) "
                  f"lambda={loss_dict['lambda']:.3f} "
                  f"tau={loss_dict['tau']:.3f}")

    return history


def evaluate_dctods(model, data, adj):
    """Evaluate D-CTODS model on test set.

    Args:
        model: Trained DCTODSModel.
        data: PyG data object.
        adj: Adjacency matrix.

    Returns:
        (accuracy, macro_f1) tuple.
    """
    model.eval()
    with torch.no_grad():
        logits, _ = model(data.x, adj)
        pred = logits[data.test_mask].argmax(dim=1)
        y_true = data.y[data.test_mask]
        acc = accuracy_score(y_true.cpu(), pred.cpu())
        f1 = f1_score(y_true.cpu(), pred.cpu(), average='macro')
    return acc, f1


def run_dctods_experiment(dataset_name, ctods_params=None, dctods_params=None,
                          n_runs=10, epochs=300):
    """Run D-CTODS experiment with ablation variants.

    Args:
        dataset_name: 'Cora', 'CiteSeer', or 'PubMed'.
        ctods_params: Parameters for CTODS initialization.
        dctods_params: D-CTODS hyperparameters.
        n_runs: Number of runs.
        epochs: Training epochs per run.

    Returns:
        dict: Results for each method variant.
    """
    print(f"\n{'='*60}")
    print(f"D-CTODS Experiment: {dataset_name}")
    print(f"{'='*60}")

    # Load dataset
    dataset = Planetoid(root=f'/tmp/{dataset_name}', name=dataset_name)
    data = dataset[0]
    n_features = dataset.num_features
    n_classes = dataset.num_classes
    n_nodes = data.num_nodes

    print(f"  Nodes: {n_nodes}, Features: {n_features}, Classes: {n_classes}")

    # Default params
    default_ctods = {
        'Cora':     {'k': 10, 'lambda_param': 3.0, 'min_size': 80, 'max_size': 600, 'k_hop': 15},
        'CiteSeer': {'k': 8,  'lambda_param': 3.0, 'min_size': 80, 'max_size': 600, 'k_hop': 15},
        'PubMed':   {'k': 8,  'lambda_param': 3.0, 'min_size': 500, 'max_size': 5000, 'k_hop': 15},
    }
    cp = ctods_params or default_ctods.get(dataset_name, default_ctods['Cora'])

    default_dctods = {
        'assignment_mode': 'direct',
        'alpha': 1.0,
        'beta': 0.1,
        'hidden_channels': 16,
        'tau_start': 2.0,
        'tau_min': 0.5,
        'anneal_rate': 3e-3,
        'lr': 0.01,
        'lr_structure': 0.001,
        'drop_rate': 0.5,
        'max_hops_mask': 5,
    }
    dp = {**default_dctods, **(dctods_params or {})}

    # Build adjacency matrix
    adj = build_adjacency_matrix(data, sparse=False)
    G = to_networkx(data, to_undirected=True)

    # Build local incidence matrix (fixed, shared across runs)
    print("\nBuilding local 1-hop incidence matrix...")
    H_local = build_local_incidence(G, n_nodes)
    print(f"  H_local shape: {H_local.shape}")

    # Run CTODS initialization (once)
    print(f"\nRunning CTODS initialization: K={cp['k']}, lambda={cp['lambda_param']}...")
    t0 = time.time()
    subgraphs = top_k_overlapping_densest_subgraphs(
        G, cp['k'], cp['lambda_param'], cp['min_size'], cp['max_size'], cp['k_hop']
    )
    ctods_time = time.time() - t0
    print(f"  CTODS found {len(subgraphs)} subgraphs in {ctods_time:.1f}s")
    for i, sg in enumerate(subgraphs):
        print(f"    Subgraph {i}: {sg.number_of_nodes()} nodes, {sg.number_of_edges()} edges")

    # Convert to logits and mask
    init_logits = ctods_to_logits(G, subgraphs, sigma=2.0)
    sparsity_mask = compute_sparsity_mask(G, subgraphs, max_hops=dp['max_hops_mask'])
    print(f"  Init logits shape: {init_logits.shape}")
    print(f"  Sparsity mask coverage: {sparsity_mask.sum().item()}/{sparsity_mask.numel()} "
          f"({100*sparsity_mask.float().mean():.1f}%)")

    # Define ablation variants
    variants = {
        'D-CTODS (CTODS init)': {
            'init_logits': init_logits,
            'sparsity_mask': sparsity_mask,
            'alpha': dp['alpha'],
        },
        'D-CTODS (random init)': {
            'init_logits': None,
            'sparsity_mask': None,
            'alpha': dp['alpha'],
        },
        'D-CTODS (no L_ctods)': {
            'init_logits': init_logits,
            'sparsity_mask': sparsity_mask,
            'alpha': 0.0,
        },
    }

    results = {name: [] for name in variants}

    for run in range(n_runs):
        seed = run * 42 + 1
        torch.manual_seed(seed)
        np.random.seed(seed)
        print(f"\n--- Run {run+1}/{n_runs} ---")

        for name, variant in variants.items():
            print(f"\n  {name}:")
            model = DCTODSModel(
                n_nodes=n_nodes,
                n_features=n_features,
                n_classes=n_classes,
                n_subgraphs=cp['k'],
                hidden_channels=dp['hidden_channels'],
                init_logits=variant['init_logits'],
                sparsity_mask=variant['sparsity_mask'],
                H_local=H_local,
                adj=adj,
                assignment_mode=dp['assignment_mode'],
                alpha=variant['alpha'],
                beta=dp['beta'],
                lambda_init=cp['lambda_param'],
                min_size=cp['min_size'],
                max_size=cp['max_size'],
                tau_start=dp['tau_start'],
                tau_min=dp['tau_min'],
                anneal_rate=dp['anneal_rate'],
                drop_rate=dp['drop_rate'],
            )

            train_dctods(model, data, adj, epochs=epochs,
                         lr=dp['lr'], lr_structure=dp['lr_structure'],
                         log_interval=epochs)  # Only print final

            acc, f1 = evaluate_dctods(model, data, adj)
            results[name].append((acc, f1))
            print(f"    -> Acc: {acc*100:.2f}%, F1: {f1*100:.2f}%")

            # Print learned lambda for the full model
            if 'no L_ctods' not in name:
                print(f"    -> Learned lambda: {model.lambda_param.item():.3f}")

            # Print subgraph sizes
            hard_sgs = model.get_hard_subgraphs()
            sizes = [len(sg) for sg in hard_sgs]
            print(f"    -> Subgraph sizes: {sizes}")

    # Print summary
    print(f"\n{'='*60}")
    print(f"Results on {dataset_name} ({n_runs} runs)")
    print(f"{'='*60}")
    print(f"{'Method':<30} {'Accuracy':>15} {'Macro-F1':>15}")
    print(f"{'-'*60}")
    for method, scores in results.items():
        accs = [s[0] for s in scores]
        f1s = [s[1] for s in scores]
        print(f"{method:<30} {np.mean(accs)*100:>5.2f} +/- {np.std(accs)*100:>4.2f}   "
              f"{np.mean(f1s)*100:>5.2f} +/- {np.std(f1s)*100:>4.2f}")

    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='D-CTODS Evaluation Pipeline')
    parser.add_argument('--dataset', type=str, default='Cora',
                        choices=['Cora', 'CiteSeer', 'PubMed'])
    parser.add_argument('--n_runs', type=int, default=10)
    parser.add_argument('--epochs', type=int, default=300)
    parser.add_argument('--assignment', type=str, default='direct',
                        choices=['direct', 'gcn'])
    parser.add_argument('--alpha', type=float, default=1.0,
                        help='Weight for CTODS structure loss')
    parser.add_argument('--beta', type=float, default=0.1,
                        help='Weight for regularization loss')
    parser.add_argument('--k', type=int, default=None)
    parser.add_argument('--lambda_param', type=float, default=None)
    parser.add_argument('--lr', type=float, default=0.01)
    parser.add_argument('--lr_structure', type=float, default=0.001)
    parser.add_argument('--ablation', action='store_true',
                        help='Run full ablation study')

    args = parser.parse_args()

    ctods_params = None
    if args.k is not None or args.lambda_param is not None:
        ctods_params = {}
        if args.k is not None:
            ctods_params['k'] = args.k
        if args.lambda_param is not None:
            ctods_params['lambda_param'] = args.lambda_param

    dctods_params = {
        'assignment_mode': args.assignment,
        'alpha': args.alpha,
        'beta': args.beta,
        'lr': args.lr,
        'lr_structure': args.lr_structure,
    }

    run_dctods_experiment(
        args.dataset,
        ctods_params=ctods_params,
        dctods_params=dctods_params,
        n_runs=args.n_runs,
        epochs=args.epochs,
    )
