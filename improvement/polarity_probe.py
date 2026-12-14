"""Polarity-Erased Mass-Mean probe (PE-MM).

Idea: in addition to a general truth direction t_G, the model's activations carry a polarity-sensitive
truth direction t_P whose sign flips between affirmative and negated statements. A probe trained only on
affirmative statements learns (roughly) t_G + t_P, which points the wrong way on negations.

PE-MM estimates t_P from an *auxiliary* statement/negation pair on a different topic, projects it out of
the activations, and then fits the repo's own mass-mean probe (probes.MMProbe) on what is left.

For an auxiliary pair (A = affirmative dataset, N = its negated version), each centered separately:
    d_A = mean(true acts in A) - mean(false acts in A)
    d_N = mean(true acts in N) - mean(false acts in N)
    t_G = (d_A + d_N) / 2      general truth direction (same sign in both polarities)
    t_P = (d_A - d_N) / 2      polarity-sensitive truth direction (flips sign)
"""
import torch as t

from probes import MMProbe  # repo module; caller puts geometry-of-truth/ on sys.path

def truth_diff(acts, labels):
    """Mass-mean truth difference: mean(true) - mean(false)."""
    return acts[labels == 1].mean(0) - acts[labels == 0].mean(0)

def pair_directions(aff_acts, aff_labels, neg_acts, neg_labels):
    """Return (t_G, t_P) for one statement/negation pair (unnormalized)."""
    d_aff = truth_diff(aff_acts, aff_labels)
    d_neg = truth_diff(neg_acts, neg_labels)
    return (d_aff + d_neg) / 2, (d_aff - d_neg) / 2

def erasure_projector(directions):
    """P = I - U U^T, where U is an orthonormal basis of the given directions (list of [d] tensors)."""
    D = t.stack(directions, dim=1)                        # [d, k]
    U, _ = t.linalg.qr(D)                                 # orthonormal basis, [d, k]
    return t.eye(D.shape[0], device=D.device, dtype=D.dtype) - U @ U.T

class PEMMProbe(MMProbe):
    """MMProbe fitted (and applied) after projecting out polarity directions.

    Same interface as the repo's probes: PEMMProbe.from_data(acts, labels, polarity_dirs=...),
    probe(acts, iid=...), probe.pred(...), probe.direction.
    """

    def __init__(self, direction, covariance=None, inv=None, projector=None, atol=1e-3):
        super().__init__(direction, covariance=covariance, inv=inv, atol=atol)
        self.projector = t.nn.Parameter(projector, requires_grad=False)

    def forward(self, x, iid=False):
        return super().forward(x @ self.projector, iid=iid)   # projector is symmetric

    def from_data(acts, labels, polarity_dirs, atol=1e-3, device='cpu'):
        P = erasure_projector([d.to(acts.device) for d in polarity_dirs])
        x = acts @ P
        pos, neg = x[labels == 1], x[labels == 0]
        pos_mean, neg_mean = pos.mean(0), neg.mean(0)
        direction = pos_mean - neg_mean                   # lies in the erased-complement subspace
        centered = t.cat([pos - pos_mean, neg - neg_mean], 0)
        covariance = centered.t() @ centered / acts.shape[0]
        return PEMMProbe(direction, covariance=covariance, projector=P, atol=atol).to(device)

    def __str__():
        return "PEMMProbe"

