import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


def _softplus_inverse(y: np.ndarray) -> np.ndarray:
    y = np.maximum(y, 1e-6)
    safe = np.where(y > 20.0, y, np.expm1(np.minimum(y, 20.0)))
    return np.where(y > 20.0, y, np.log(np.maximum(safe, 1e-30)))


class SoftBinningLayer(nn.Module):
    def __init__(self, n_features: int, n_bins: int, init_boundaries: np.ndarray):
        # init_boundaries: (n_features, n_bins-1), percentile-based
        super().__init__()
        self.n_features = n_features
        self.n_bins = n_bins

        # First boundary is a free (unconstrained) parameter — can be negative
        self.b0 = nn.Parameter(torch.tensor(init_boundaries[:, 0], dtype=torch.float32))

        # Remaining boundaries encoded as positive diffs via softplus, so monotonicity is guaranteed
        if n_bins > 2:
            diffs = np.maximum(np.diff(init_boundaries, axis=1), 1e-6)  # (n_features, n_bins-2)
            self.raw_diffs = nn.Parameter(torch.tensor(_softplus_inverse(diffs), dtype=torch.float32))

        # to prevent vanishing gradients for large values of x-t, use beta as a learned scaler as well
        if init_boundaries.shape[1] > 1:
            scale = (init_boundaries.max(axis=1) - init_boundaries.min(axis=1)) / (n_bins - 1)
        else:
            scale = np.abs(init_boundaries[:, 0])
        scale = np.maximum(scale, 1e-6)
        self.log_beta = nn.Parameter(torch.tensor(np.clip(-np.log(scale), -8, None), dtype=torch.float32))

    @property
    def boundaries(self) -> torch.Tensor:
        b0 = self.b0.unsqueeze(1)  # (n_features, 1)
        if self.n_bins == 2:
            return b0
        diffs = F.softplus(self.raw_diffs)  # (n_features, n_bins-2), all positive
        rest = b0 + torch.cumsum(diffs, dim=1)  # (n_features, n_bins-2)
        return torch.cat([b0, rest], dim=1)  # (n_features, n_bins-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, n_features) -> (batch, n_features, n_bins)
        tau = self.boundaries  # (n_features, k-1)
        beta = torch.exp(self.log_beta)  # (n_features,)
        diff = x.unsqueeze(2) - tau.unsqueeze(0)  # (batch, n_features, k-1)
        sig = torch.sigmoid(beta[None, :, None] * diff)  # (batch, n_features, k-1)
        p0 = 1.0 - sig[:, :, :1]
        p_mid = sig[:, :, :-1] - sig[:, :, 1:]
        pk = sig[:, :, -1:]
        return torch.cat([p0, p_mid, pk], dim=2)  # (batch, n_features, k)

    def get_hard_boundaries(self) -> np.ndarray:
        with torch.no_grad():
            return self.boundaries.cpu().numpy()  # (n_features, n_bins-1)
