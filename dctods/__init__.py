"""D-CTODS: Differentiable Constrained Top-K Overlapping Densest Subgraphs.

Makes CTODS's density-diversity objective differentiable and jointly
optimizable with downstream HGNN+ node classification.
"""

from dctods.gumbel import gumbel_sigmoid, GumbelSigmoidSampler
from dctods.soft_objectives import soft_density, soft_jaccard_distance, soft_ctods_objective
from dctods.hgnn_conv import HypergraphConv, DCTODS_HGNNP
from dctods.assignment_net import AssignmentNetwork, DirectLogits
from dctods.init_from_ctods import ctods_to_logits, compute_sparsity_mask
from dctods.dctods_model import DCTODSModel
