"""Pose-selection network: score a whole candidate SET for one protein pair, not one pose at a time.

Why a new model rather than a retrained old one -- three defects measured in the existing
`BatchedGraphMatchingModel` (see DB5_PAIRHEAD_FINDINGS.md):

1. **Intra-patch structure was discarded.** `create_graph` built mesh edges with edge features and
   `create_bipartite_graph` then ignored them, keeping only A->B nearest-neighbour edges. Each
   vertex could see five partners across the interface and nothing about its own surface.
2. **Information flowed one way.** Edges were `[a_idx, b_idx + n_a]` only. Measured: perturbing
   every B node feature changes the A-side output by exactly 0.0 -- A nodes were never updated by
   anything, yet `global_mean_pool` averaged them in, so half the pooled vector was raw projected
   input.
3. **Sigmoid + regression saturated the output.** 45% of candidates scored below 1e-4 and a case
   had ~171 distinct values out of ~800 -- no resolution left where re-ranking needs it.

And one task-level change that matters more than any of them: the failure mode is not "the scorer
is blind", it is "the scorer cannot separate its own top 10". Restricted to cases that contain a
<5 A pose, the old net put the best one at median rank 5 and inside the top 10 two thirds of the
time, but picked it first only 23% of the time. Scoring candidates independently cannot fix that,
so the set Transformer here lets candidates be judged against each other.

Geometry enters only through SE(3)-invariant edge features (distance, normal agreement, feature
cosine). The pose is not otherwise visible to the network, so a pose and its globally rotated copy
score identically by construction.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import TransformerConv
from torch_geometric.utils import softmax as pyg_softmax
from torch_scatter import scatter_add

EDGE_DIM = 6      # dist, normal_dot, feat_cos, is_intra_A, is_intra_B, is_cross


class GTLayer(nn.Module):
    """TransformerConv + FFN, each with a residual and a norm.

    The residual around the convolution is the one the previous implementation was missing; input
    and output dims already matched, so its absence was an oversight rather than a constraint.
    """

    def __init__(self, dim, edge_dim, heads, dropout=0.1):
        super().__init__()
        self.conv = TransformerConv(dim, dim, heads=heads, edge_dim=edge_dim,
                                    dropout=dropout, concat=False)
        self.n1 = nn.LayerNorm(dim)
        self.n2 = nn.LayerNorm(dim)
        self.ffn = nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                 nn.Dropout(dropout), nn.Linear(dim * 2, dim))

    def forward(self, x, edge_index, edge_attr):
        x = self.n1(x + self.conv(x, edge_index, edge_attr))
        x = self.n2(x + self.ffn(x))
        return x


class AttentionPool(nn.Module):
    """Learned weighted mean over a graph's nodes.

    Mean pooling washes out the local contact detail that distinguishes two near-identical poses,
    which is exactly the discrimination this model exists to make.
    """

    def __init__(self, dim):
        super().__init__()
        self.gate = nn.Linear(dim, 1)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x, batch, n_graphs):
        w = pyg_softmax(self.gate(x), batch, num_nodes=x.size(0))
        return scatter_add(w * self.proj(x), batch, dim=0, dim_size=n_graphs)


class CandidateEncoder(nn.Module):
    """One candidate (a posed patch pair) -> one vector."""

    def __init__(self, node_dim=128, extra_node_dim=3, hidden=192, heads=4, layers=4,
                 dropout=0.1):
        super().__init__()
        self.node_proj = nn.Linear(node_dim + extra_node_dim + 1, hidden)  # +1 node type
        self.edge_proj = nn.Sequential(nn.Linear(EDGE_DIM, hidden), nn.GELU(),
                                       nn.Linear(hidden, hidden))
        self.layers = nn.ModuleList([GTLayer(hidden, hidden, heads, dropout)
                                     for _ in range(layers)])
        self.pool = AttentionPool(hidden)
        self.hidden = hidden

    def forward(self, x, edge_index, edge_attr, batch, n_graphs):
        h = self.node_proj(x)
        e = self.edge_proj(edge_attr)
        for layer in self.layers:
            h = layer(h, edge_index, e)
        return self.pool(h, batch, n_graphs)


class SetScorer(nn.Module):
    """Candidate-set Transformer: refine each candidate's vector against the others in its case.

    Permutation-equivariant and position-free, so the number of candidates may differ between
    training (subsampled lists) and inference (~800). Padding is handled by a key mask.
    """

    def __init__(self, dim, heads=4, layers=2, dropout=0.1):
        super().__init__()
        self.blocks = nn.ModuleList([
            nn.ModuleDict(dict(
                attn=nn.MultiheadAttention(dim, heads, dropout=dropout, batch_first=True),
                n1=nn.LayerNorm(dim), n2=nn.LayerNorm(dim),
                ffn=nn.Sequential(nn.Linear(dim, dim * 2), nn.GELU(),
                                  nn.Dropout(dropout), nn.Linear(dim * 2, dim))))
            for _ in range(layers)])

    def forward(self, h, pad_mask):
        for b in self.blocks:
            a, _ = b['attn'](h, h, h, key_padding_mask=pad_mask, need_weights=False)
            h = b['n1'](h + a)
            h = b['n2'](h + b['ffn'](h))
        return h


class PoseSelector(nn.Module):
    """Encoder -> set Transformer -> three heads.

    rank    : within-case ordering, the product. No sigmoid -- a ranking loss does not need one
              and it was measurably destroying resolution.
    quality : absolute P(this pose is acceptable), trained with BCEWithLogits on the logit.
    abstain : case-level P(this pool contains any good pose). 35% of pools contain none, and a
              listwise loss trained only on pools that have a winner learns to always name one.
    """

    def __init__(self, node_dim=128, extra_node_dim=3, scalar_dim=8, hidden=192,
                 heads=4, enc_layers=4, set_layers=2, dropout=0.1):
        super().__init__()
        self.encoder = CandidateEncoder(node_dim, extra_node_dim, hidden, heads,
                                        enc_layers, dropout)
        self.scalar_proj = nn.Sequential(nn.LayerNorm(scalar_dim),
                                         nn.Linear(scalar_dim, hidden // 2), nn.GELU())
        self.merge = nn.Linear(hidden + hidden // 2, hidden)
        self.set = SetScorer(hidden, heads, set_layers, dropout)
        self.rank_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(),
                                       nn.Linear(hidden // 2, 1))
        self.qual_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(),
                                       nn.Linear(hidden // 2, 1))
        self.abstain_head = nn.Sequential(nn.Linear(hidden, hidden // 2), nn.GELU(),
                                          nn.Linear(hidden // 2, 1))

    def encode(self, g, n_graphs):
        """Per-candidate vectors. Split out so inference can chunk over ~800 candidates while the
        set Transformer still sees all of them at once."""
        h = self.encoder(g['x'], g['edge_index'], g['edge_attr'], g['batch'], n_graphs)
        s = self.scalar_proj(g['scalars'])
        return self.merge(torch.cat([h, s], dim=-1))

    def forward_sets(self, h, pad_mask):
        """h: (B, N, D) candidate vectors, pad_mask: (B, N) True where padded."""
        z = self.set(h, pad_mask)
        rank = self.rank_head(z).squeeze(-1)
        qual = self.qual_head(z).squeeze(-1)
        valid = (~pad_mask).unsqueeze(-1).float()
        pooled = (z * valid).sum(1) / valid.sum(1).clamp(min=1)
        abstain = self.abstain_head(pooled).squeeze(-1)
        rank = rank.masked_fill(pad_mask, float('-inf'))
        return rank, qual, abstain
