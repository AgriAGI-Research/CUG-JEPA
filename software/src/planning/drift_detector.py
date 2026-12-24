"""Drift detection for continual corruption streams.

Two complementary signals detect the two kinds of distribution shift the
CUG-AdaJEPA method targets:

1. **Local entropy** (abrupt shift): coefficient of variation of recent
   prediction losses over a sliding window. A sudden spike means the model was
   just hit by a new corruption type.
2. **Global KL** (gradual forgetting): diagonal-Gaussian KL between the current
   EMA representation statistics and a once-anchored clean source-domain
   statistic. A slow monotonic rise means the model is drifting away from its
   source knowledge.

A severity level ("severe"/"moderate"/"mild") is derived from both signals and
drives the conditional-reset ("first-aid") knowledge-protection trigger.
"""

import torch


class DriftDetector:
    def __init__(
        self,
        window=10,
        kl_high=2.0,
        kl_mid=1.0,
        ent_high=1.0,
        ent_mid=0.5,
        ema_gamma=0.9,
    ):
        self.window = int(window)
        self.kl_high = float(kl_high)
        self.kl_mid = float(kl_mid)
        self.ent_high = float(ent_high)
        self.ent_mid = float(ent_mid)
        self.ema_gamma = float(ema_gamma)

        self._loss_win = []  # recent prediction losses (for local entropy)
        self._src_mu = None
        self._src_var = None
        self._cur_mu = None
        self._cur_var = None
        self.entropy = 0.0
        self.kl = 0.0

    def anchor_source(self, z):
        """Anchor the source-domain diagonal-Gaussian statistic from clean obs.

        z: (N, d) float tensor of clean source embeddings (flattened).
        """
        z = z.float()
        self._src_mu = z.mean(dim=0)
        self._src_var = z.var(dim=0, unbiased=False).clamp_min(1e-6)

    def update(self, pred_loss, z):
        """Update both signals from one MPC step. Returns (entropy, kl)."""
        # Local entropy: CV of the recent-loss window.
        self._loss_win.append(float(pred_loss))
        if len(self._loss_win) > self.window:
            self._loss_win.pop(0)
        if len(self._loss_win) >= 2:
            l = torch.tensor(self._loss_win, dtype=torch.float32)
            mu = l.mean()
            std = l.std(unbiased=False)
            self.entropy = float(std / (mu + 1e-8))

        # Global KL: EMA current statistic vs anchored source.
        z = z.float()
        mu_t = z.mean(dim=0)
        var_t = z.var(dim=0, unbiased=False).clamp_min(1e-6)
        if self._cur_mu is None:
            self._cur_mu, self._cur_var = mu_t, var_t
        else:
            g = self.ema_gamma
            self._cur_mu = g * self._cur_mu + (1 - g) * mu_t
            self._cur_var = g * self._cur_var + (1 - g) * var_t
        if self._src_mu is not None:
            self.kl = float(self._diag_gauss_kl(self._cur_mu, self._cur_var,
                                                self._src_mu, self._src_var))
        return self.entropy, self.kl

    @staticmethod
    def _diag_gauss_kl(mu_t, var_t, mu_s, var_s):
        """KL(N(mu_t, var_t) || N(mu_s, var_s)) for diagonal Gaussians."""
        return 0.5 * torch.sum(
            var_t / var_s + (mu_t - mu_s).pow(2) / var_s - 1 + torch.log(var_s / var_t)
        )

    def level(self):
        """Severity from both signals; the max of the two thresholds wins."""
        if self.kl >= self.kl_high or self.entropy >= self.ent_high:
            return "severe"
        if self.kl >= self.kl_mid or self.entropy >= self.ent_mid:
            return "moderate"
        return "mild"
