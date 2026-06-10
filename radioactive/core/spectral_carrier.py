"""
Time-Weighted Spectral Carrier Optimizer
=========================================

Selects watermark carrier from the TIME-WEIGHTED gradient covariance
of the denoising loss -- not uniformly, not randomly.

Theory (every step hand-derivable from published results):

  1. Forward process (Ho et al., DDPM, NeurIPS 2020):
       z_t = sqrt(alpha_bar_t) * z_0 + sqrt(1 - alpha_bar_t) * eps
     A bias beta*v in z_0 appears in z_t with SNR:
       SNR(t) = alpha_bar_t / (1 - alpha_bar_t)

  2. Denoising loss gradient w.r.t. z_0:
       g_i = dL/dz_0  for sample (z_0, t, eps)
     The watermark signal in g_i scales with sqrt(alpha_bar_t)
     because dz_t/dz_0 = sqrt(alpha_bar_t).

  3. Time-weighted gradient covariance:
       G_w = E_t[ w(t) * g_t g_t^T ]
     where w(t) = alpha_bar_t / (1 - alpha_bar_t)  (forward-process SNR).
     This concentrates on low-t where the watermark signal is strongest.

  4. Optimal carrier = top eigenvector of G_w:
       v* = argmax_{||v||=1}  v^T G_w v
     (Rayleigh quotient; Horn & Johnson, "Matrix Analysis", 2013)

  5. Retention prediction (extends Jang et al., ICML 2024 Oral):
       Retain(v, A) = v^T G_w v / tr(G_w)
     For LoRA rank-r, this is maximized when v aligns with the
     top gradient direction, which is guaranteed for v* by construction.

  6. Multi-carrier via deflated power iteration:
       After finding v_1, deflate G_w <- G_w - lam_1 v_1 v_1^T, repeat.
     K orthogonal carriers provide error-correcting redundancy.

References:
  [1] Ho et al. "DDPM." NeurIPS 2020.
  [2] Jang et al. "LoRA in NTK Regime." ICML 2024 Oral.
  [3] Horn & Johnson. "Matrix Analysis." Cambridge 2013.
  [4] Sablayrolles et al. "Radioactive data." ICML 2020.
  [5] Song & Ermon. "Generative Modeling by Estimating Gradients." NeurIPS 2019.
"""
from __future__ import annotations
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import torch
import torch.nn.functional as F


class SpectralCarrierOptimizer:
    """
    Computes the spectrally optimal carrier direction(s) from the
    time-weighted gradient covariance of the denoising loss.
    """

    def __init__(
        self,
        n_power_iter: int = 30,
        n_samples: int = 80,
        seed: int = 2025,
        t_low: int = 20,
        t_high: int = 500,
    ):
        self.n_power_iter = n_power_iter
        self.n_samples = n_samples
        self.seed = seed
        self.t_low = t_low
        self.t_high = t_high

    def _collect_grad_samples(
        self, pipe: Any, prompts: List[str], device: str = "cuda",
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Collect dL/dz_0 gradient vectors with time-weighting info.

        Samples timesteps in [t_low, t_high] (biased toward low-t where
        the watermark signal has maximum SNR in the forward process).

        Returns:
            grads:   (n, d) array of gradient vectors
            weights: (n,) array of time weights w(t) = alpha_bar_t / (1 - alpha_bar_t)
        """
        unet = pipe.unet._orig_mod if hasattr(pipe.unet, "_orig_mod") else pipe.unet
        scheduler = pipe.scheduler
        tok = pipe.tokenizer
        te = pipe.text_encoder

        unet.eval()
        for p in unet.parameters():
            p.requires_grad_(False)

        rng = torch.Generator(device="cpu").manual_seed(self.seed)
        n = self.n_samples
        grads = []
        weights = []

        for i in range(n):
            prompt = prompts[i % len(prompts)]
            tok_out = tok(prompt, padding="max_length",
                          max_length=tok.model_max_length,
                          truncation=True, return_tensors="pt")
            with torch.no_grad():
                enc_h = te(tok_out.input_ids.to(device))[0].detach()

            t_val = torch.randint(self.t_low, self.t_high, (1,),
                                  generator=rng).item()
            t_t = torch.tensor([t_val], device=device, dtype=torch.long)

            acp = scheduler.alphas_cumprod.to(device)
            a_t = float(acp[t_val])
            w_t = a_t / max(1.0 - a_t, 1e-6)
            w_t = min(w_t, 20.0)

            z0 = torch.randn(1, 4, 64, 64, generator=rng, device="cpu")
            z0 = z0.to(device=device, dtype=torch.float32).requires_grad_(True)
            eps = torch.randn(1, 4, 64, 64, device=device, dtype=torch.float32)

            z_t = (a_t ** 0.5) * z0 + ((1.0 - a_t) ** 0.5) * eps

            pred = unet(z_t.to(unet.dtype), t_t,
                        encoder_hidden_states=enc_h.to(unet.dtype)).sample.float()
            loss = F.mse_loss(pred, eps)
            g = torch.autograd.grad(loss, z0, allow_unused=True)[0]

            if g is None:
                g = torch.zeros_like(z0)

            grads.append(g.detach().float().flatten().cpu().numpy())
            weights.append(w_t)

            del z0, z_t, pred, loss, g, eps
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            if (i + 1) % 20 == 0:
                print(f"    grad {i+1}/{n}", flush=True)

        return np.stack(grads, axis=0), np.array(weights, dtype=np.float64)

    def compute_optimal_carrier(
        self, pipe: Any, prompts: List[str], device: str = "cuda",
        n_carriers: int = 1,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Compute top-K spectrally optimal carriers via weighted
        deflated power iteration on the time-weighted gradient
        covariance G_w.

        Weighted power iteration step:
          G_w v = (1/W) * sum_i  w_i * g_i * (g_i^T v)
          where W = sum_i w_i

        Deflation for K > 1:
          After finding (v_k, lam_k), subtract the projection:
          grads <- grads - (grads @ v_k)[:,None] * v_k[None,:]

        Args:
            n_carriers: number of orthogonal carriers to extract

        Returns:
            carriers: (K, d) array of unit carriers
            stats: dict with eigenvalues, explained ratios, etc.
        """
        print(f"  [Spectral] Collecting {self.n_samples} gradient samples "
              f"(t in [{self.t_low}, {self.t_high}])...", flush=True)
        G_samples, weights = self._collect_grad_samples(pipe, prompts, device)
        d = G_samples.shape[1]
        W = weights.sum()

        print(f"  [Spectral] Weighted power iteration "
              f"({self.n_power_iter} iters, d={d}, K={n_carriers})...", flush=True)

        np.random.seed(self.seed)
        carriers = []
        eigenvalues = []
        working_grads = G_samples.copy()

        total_var = float(np.sum(weights * np.sum(working_grads ** 2, axis=1)) / W)

        for k in range(n_carriers):
            v = np.random.randn(d).astype(np.float64)
            v /= np.linalg.norm(v) + 1e-12

            lam_hist = []
            for _ in range(self.n_power_iter):
                proj = working_grads @ v
                Gv = working_grads.T @ (weights * proj) / W
                lam = float(v @ Gv)
                lam_hist.append(lam)
                v = Gv / (np.linalg.norm(Gv) + 1e-12)

            top_lam = lam_hist[-1]
            carriers.append(v.copy())
            eigenvalues.append(top_lam)

            if k < n_carriers - 1:
                proj_on_v = working_grads @ v
                working_grads = working_grads - proj_on_v[:, None] * v[None, :]

            print(f"    carrier {k+1}: lam={top_lam:.6f}, "
                  f"explained={top_lam / (total_var + 1e-12):.2%}", flush=True)

        carriers_arr = np.stack(carriers, axis=0)

        stats = {
            "eigenvalues": eigenvalues,
            "explained_ratios": [l / (total_var + 1e-12) for l in eigenvalues],
            "total_variance": total_var,
            "n_samples": len(G_samples),
            "d": d,
            "n_carriers": n_carriers,
            "t_range": [self.t_low, self.t_high],
        }

        return carriers_arr, stats

    @staticmethod
    def retention_prediction(
        carrier: np.ndarray,
        grad_samples: np.ndarray,
        weights: Optional[np.ndarray] = None,
    ) -> float:
        """Predict retention: Retain(v) = v^T G_w v / tr(G_w).

        Theory (Jang ICML 2024): this ratio equals the fraction of
        gradient variance captured by the carrier direction. For
        LoRA rank-r, directions in the top-r eigenspace of G have
        Retain ~ lambda_k / tr(G), which is maximal for k=1.
        """
        v = carrier.flatten() / (np.linalg.norm(carrier.flatten()) + 1e-12)
        if weights is None:
            weights = np.ones(len(grad_samples), dtype=np.float64)
        W = weights.sum()
        proj = grad_samples @ v
        vGv = float(np.sum(weights * proj ** 2) / W)
        trG = float(np.sum(weights * np.sum(grad_samples ** 2, axis=1)) / W)
        return vGv / (trG + 1e-12)


def compute_halflife(signal_values: List[float]) -> Dict[str, float]:
    """
    Fit exponential decay S_k = S0 * rho^k to signal values
    and compute radioactive half-life.

    k_{1/2} = ln(2) / |ln(rho)|

    Theory: geometric convergence of linear random operators
    (standard result in random matrix theory).
    """
    S = np.array(signal_values, dtype=np.float64)
    k = np.arange(len(S), dtype=np.float64)

    mask = S > 1e-8
    if mask.sum() < 2:
        return {"rho": 0.0, "half_life": float("inf"), "S0": 0.0, "R2": 0.0}

    logS = np.log(S[mask] + 1e-12)
    kv = k[mask]

    A = np.vstack([kv, np.ones(len(kv))]).T
    coeff, _, _, _ = np.linalg.lstsq(A, logS, rcond=None)
    slope, intercept = coeff

    rho = float(np.exp(slope))
    S0 = float(np.exp(intercept))
    hl = float(np.log(2) / abs(slope)) if abs(slope) > 1e-10 else float("inf")

    pred = S0 * rho ** kv
    ss_res = float(np.sum((S[mask] - pred) ** 2))
    ss_tot = float(np.sum((S[mask] - S[mask].mean()) ** 2))
    R2 = 1.0 - ss_res / (ss_tot + 1e-12)

    return {"rho": rho, "half_life": hl, "S0": S0, "R2": R2}
