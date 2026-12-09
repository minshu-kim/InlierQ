"""Select spatial sites from channel-L1 task gradients (InlierQ, Eqs. 9-11)."""

from collections import Counter
from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class GaussianInliers:
    threshold: float = 0.9

    def __post_init__(self):
        if not 0 < self.threshold <= 1:
            raise ValueError("The inlier posterior threshold must be in (0, 1]")

    def settings(self):
        return {
            "method": "gmm_em",
            "components": 2,
            "score": "channel_l1_task_gradient",
            "fit_scope": "one image and one output feature map",
            "inlier_component": "higher fitted mean",
            "posterior_threshold": self.threshold,
            "em_max_iter": MAX_ITER,
            "em_mean_log_likelihood_tol": TOLERANCE,
            "standardized_variance_floor": VAR_FLOOR,
        }

    @classmethod
    def from_settings(cls, config):
        rule = cls(config["posterior_threshold"])
        if config != rule.settings():
            raise ValueError("Incompatible GMM selection settings")
        return rule


MAX_ITER = 100
TOLERANCE = 1e-5
VAR_FLOOR = 1e-6


@torch.no_grad()
def fit_posterior(scores):
    """Return P(higher-mean component | score), or None for an unidentifiable fit."""
    x = scores.detach().reshape(-1).to(torch.float64)
    if not torch.isfinite(x).all():
        raise ValueError("Nonfinite volume saliency")
    if x.numel() < 2:
        return None, "degenerate"
    std, mean = torch.std_mean(x, unbiased=False)
    if std == 0:
        return None, "degenerate"
    # An affine change of units preserves posterior probabilities. No log-score transform.
    x = ((x - mean) / std).unsqueeze(1)
    high = x[:, 0] > 0
    responsibilities = torch.stack((~high, high), dim=1).to(x.dtype)
    previous = None
    status = "iteration_limit"
    for _ in range(MAX_ITER):
        mass = responsibilities.sum(0)
        if (mass <= 1e-12).any():
            return None, "degenerate"
        means = (responsibilities * x).sum(0) / mass
        sq_dist = (x - means).square()
        variances = ((responsibilities * sq_dist).sum(0) / mass).clamp_min(VAR_FLOOR)
        log_joint = (mass / x.size(0)).log() - 0.5 * (variances.log() + sq_dist / variances)
        normalizer = torch.logaddexp(log_joint[:, 0], log_joint[:, 1])
        responsibilities = (log_joint - normalizer[:, None]).exp()
        likelihood = normalizer.mean()
        if previous is not None and (likelihood - previous).abs() <= TOLERANCE:
            status = "converged"
            break
        previous = likelihood
    if (means[0] - means[1]).abs() < 1e-8:
        return None, "degenerate"
    return responsibilities.index_select(1, means.argmax().view(1)).flatten(), status


def select_maps(gradient, output, rule, audit):
    """Return one variable-length index tensor per image and update aggregate counts."""
    if output.ndim != 4 or (gradient is not None and gradient.shape != output.shape):
        raise ValueError("Expected matching NCHW task-gradient and output shapes")
    scores = None if gradient is None else gradient.detach().float().abs().sum(1).flatten(1)
    n = output.shape[-2] * output.shape[-1]
    result = []
    for i in range(output.shape[0]):
        indices = torch.empty(0, dtype=torch.long, device=output.device)
        if scores is None:
            status = "unused"
        else:
            posterior, status = fit_posterior(scores[i])
            if posterior is not None:
                indices = torch.where(posterior >= rule.threshold)[0]
        audit["maps"] += 1
        audit["total_sites"] += n
        audit["selected_sites"] += indices.numel()
        audit["empty_maps"] += int(indices.numel() == 0)
        audit[status + "_maps"] += 1
        result.append(indices)
    return result


def selection_report(audit: Counter):
    return {**audit, "selected_fraction": audit["selected_sites"] / max(1, audit["total_sites"])}
