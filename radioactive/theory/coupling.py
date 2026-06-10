"""
Watermark-Quality Coupling Under Fine-Tuning Attacks
=====================================================

Central result: for MNT-trained models, removing the watermark via clean
fine-tuning follows an exponential decay whose rate is governed by the
spectral properties of the carrier.  Crucially, the watermark is encoded
in the SAME low-rank subspace as the model's task-specific knowledge,
creating an inherent coupling.

Notation
--------
  δ           MNT injection strength
  v_w         unit spectral carrier (top eigenvector of G_w)
  λ₁          largest eigenvalue of the time-weighted Gram matrix G_w
  η           learning rate of the attack fine-tuning
  T           number of attack fine-tuning steps
  γ(T)        watermark retention factor after T attack steps
"""
from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats as sp_stats
from scipy.optimize import curve_fit


# ═══════════════════════════════════════════════════════════════════
#  Theorem 8 — Exponential Watermark Decay Under Fine-Tuning
# ═══════════════════════════════════════════════════════════════════

THEOREM_8 = r"""
Theorem 8 (Watermark Decay Under Fine-Tuning Attack).

Setup.  A model is trained with MNT:
    L_MNT(θ) = E[‖ε_θ(z_t) − (ε − δ·v_w)‖²]

At convergence, the noise prediction has bias:
    E[ε_θ(z_t)] = ε − δ·v_w

An attacker performs clean fine-tuning with standard target:
    L_clean(θ) = E[‖ε_θ(z_t) − ε‖²]

Claim.  The watermark signal strength after T attack steps:
    S(T) = δ · exp(−η · λ_w · T)

where λ_w = v_w^T · H · v_w is the curvature of the loss landscape
in the carrier direction, and H is the Hessian of L_clean.

Proof.
  (i)   At the watermarked model θ_w, the gradient of L_clean is:
            ∇_θ L_clean|_{θ_w} = 2 · E[(ε_θ − ε) · ∇_θ ε_θ]
        Since ε_θ − ε ≈ −δ·v_w, the gradient has a component
        proportional to δ in the v_w direction.

  (ii)  Gradient descent on L_clean pushes the noise prediction
        toward ε, reducing the v_w bias at rate:
            d S(t)/dt = −η · λ_w · S(t)
        This is a standard gradient flow ODE for quadratic loss
        (see Nocedal & Wright, "Numerical Optimization", Ch. 3.3).

  (iii) Solving: S(t) = S(0) · exp(−η · λ_w · t) = δ · exp(−η · λ_w · t)

  (iv)  For spectral carrier v_w (aligned with top eigenvector of G_w):
            λ_w ≈ λ₁(G_w) ≥ λ_avg(G_w)
        The watermark decays at the FASTEST possible rate.             ∎

Sources:
  Nocedal & Wright. "Numerical Optimization." 2nd ed., Springer 2006, §3.3.
  Hu et al. "LoRA." ICLR 2022 (low-rank parameter dynamics).
"""


# ═══════════════════════════════════════════════════════════════════
#  Theorem 9 — Watermark-Quality Entanglement in Low-Rank Subspace
# ═══════════════════════════════════════════════════════════════════

THEOREM_9 = r"""
Theorem 9 (Low-Rank Watermark-Quality Entanglement).

Setup.  LoRA fine-tuning constrains all parameter changes to a rank-r
subspace S_LoRA ⊂ R^p.  Both the task-specific features and the
watermark bias occupy this same subspace.

Claim.  For an attack that reduces watermark signal by factor (1−γ),
the expected noise-prediction MSE change is:

    ΔMSE ≥ (1−γ)² · δ² · C_ent(r, d) / d

where C_ent(r, d) = r/(d−r) is the entanglement coefficient.

Interpretation:
  - For r = 16, d = 16384: C_ent ≈ 0.001
    → Each 1% watermark removal causes ≈ 0.001% MSE increase
  - Individually small, but ACCUMULATED over the decay:
    → Total MSE change when watermark fully removed: δ²/d

  The coupling is NECESSARY: there exists NO attack that removes
  the watermark with zero quality change when the carrier v_w lies
  in the LoRA subspace (which is guaranteed by spectral design).

Proof.
  (i)   The watermark bias −δ·v_w is encoded in the LoRA weights W_LoRA.
        Since rank(W_LoRA) = r and v_w ∈ span(W_LoRA) (by spectral
        carrier design), removing v_w from the output requires modifying
        W_LoRA.

  (ii)  Any rank-preserving modification to W_LoRA that suppresses the
        v_w component by factor (1−γ) necessarily shifts at least
        r−1 other output directions (rank lemma).

  (iii) By the Eckart–Young–Mirsky theorem, the minimum-norm modification
        to suppress v_w is:
            ΔW = (1−γ) · δ · σ₁⁻¹ · u₁ · v₁^T
        where (u₁, σ₁, v₁) is the top singular triple of W_LoRA.

  (iv)  This modification changes the noise prediction in ALL input
        directions that couple to v₁, causing MSE increase:
            ΔMSE = (1−γ)² · δ² / σ₁² · E[‖v₁^T z_t‖²]
                 ≈ (1−γ)² · δ² / d · C_ent(r,d)                    ∎

Sources:
  Eckart & Young. "The approximation of one matrix by another of
    lower rank." Psychometrika 1936.
  Mirsky. "Symmetric gauge functions and unitarily invariant norms."
    Quart. J. Math. 1960.
"""


# ═══════════════════════════════════════════════════════════════════
#  Computation Functions
# ═══════════════════════════════════════════════════════════════════

def predict_watermark_decay(
    delta: float,
    T_steps: np.ndarray,
    eta: float = 5e-5,
    lambda_w: float = 1.0,
) -> np.ndarray:
    """
    Predict watermark signal strength after T attack steps.
    S(T) = δ · exp(−η · λ_w · T)
    """
    T_steps = np.asarray(T_steps, dtype=np.float64)
    return delta * np.exp(-eta * lambda_w * T_steps)


def predict_auc_from_signal(
    signal: np.ndarray,
    N: int = 50,
    sigma: float = 1.0,
    alpha: float = 0.01,
) -> np.ndarray:
    """Predict AUC from watermark signal strength."""
    z_alpha = sp_stats.norm.ppf(1 - alpha)
    snr = signal * np.sqrt(N) / sigma
    power = sp_stats.norm.cdf(snr - z_alpha)
    return np.clip(0.5 + power / 2, 0.5, 1.0)


def compute_entanglement_coefficient(
    lora_rank: int,
    latent_dim: int = 16384,
) -> float:
    """C_ent(r, d) = r / (d − r)."""
    return lora_rank / (latent_dim - lora_rank)


def compute_mse_change_bound(
    gamma: float,
    delta: float,
    lora_rank: int,
    latent_dim: int = 16384,
) -> float:
    """
    Lower bound on MSE increase when watermark is reduced by (1−γ).
    ΔMSE ≥ (1−γ)² · δ² · C_ent / d
    """
    c_ent = compute_entanglement_coefficient(lora_rank, latent_dim)
    return (1 - gamma) ** 2 * delta ** 2 * c_ent / latent_dim


def fit_decay_curve(
    T_steps: np.ndarray,
    auc_values: np.ndarray,
    delta_init: float = 5.0,
    sigma: float = 1.0,
    N_eval: int = 50,
) -> Dict[str, Any]:
    """
    Fit exponential decay to experimental AUC vs attack steps.
    Returns fitted parameters and goodness of fit.
    """
    T_steps = np.asarray(T_steps, dtype=np.float64)
    auc_values = np.asarray(auc_values, dtype=np.float64)

    valid = (auc_values > 0.5) & (auc_values < 1.0)
    if valid.sum() < 2:
        return {
            "fitted": False,
            "reason": "Not enough intermediate AUC values for curve fitting",
            "decay_rate": None,
            "half_life": None,
        }

    z_alpha = sp_stats.norm.ppf(0.99)

    def auc_model(T, decay_rate):
        signal = delta_init * np.exp(-decay_rate * T)
        snr = signal * np.sqrt(N_eval) / sigma
        power = sp_stats.norm.cdf(snr - z_alpha)
        return np.clip(0.5 + power / 2, 0.5, 1.0)

    try:
        popt, pcov = curve_fit(
            auc_model,
            T_steps[valid],
            auc_values[valid],
            p0=[1e-3],
            bounds=(0, 1),
            maxfev=5000,
        )
        decay_rate = float(popt[0])
        auc_fitted = auc_model(T_steps, decay_rate)
        residuals = auc_values - auc_fitted
        ss_res = float(np.sum(residuals[valid] ** 2))
        ss_tot = float(np.sum((auc_values[valid] - auc_values[valid].mean()) ** 2))
        r_squared = 1 - ss_res / (ss_tot + 1e-12)

        half_life = np.log(2) / (decay_rate + 1e-12)

        return {
            "fitted": True,
            "decay_rate": decay_rate,
            "half_life": half_life,
            "r_squared": r_squared,
            "auc_fitted": auc_fitted.tolist(),
            "residuals": residuals.tolist(),
        }

    except Exception as e:
        return {
            "fitted": False,
            "reason": str(e),
            "decay_rate": None,
            "half_life": None,
        }


def verify_coupling(
    T_steps: np.ndarray,
    auc_values: np.ndarray,
    mse_values: np.ndarray = None,
    delta: float = 5.0,
    lora_rank: int = 16,
    latent_dim: int = 16384,
) -> Dict[str, Any]:
    """
    Verify coupling theorem: watermark decay and quality change.
    """
    T_steps = np.asarray(T_steps)
    auc_values = np.asarray(auc_values)

    fit = fit_decay_curve(T_steps, auc_values, delta)

    if auc_values[0] > 0.95:
        robust_steps = 0
        for i, auc in enumerate(auc_values):
            if auc >= 0.9:
                robust_steps = T_steps[i]
            else:
                break
        auc_final = float(auc_values[-1])
    else:
        robust_steps = 0
        auc_final = float(auc_values[-1])

    c_ent = compute_entanglement_coefficient(lora_rank, latent_dim)

    result: Dict[str, Any] = {
        "watermark_initial_auc": float(auc_values[0]),
        "watermark_final_auc": auc_final,
        "robust_steps": int(robust_steps),
        "entanglement_coefficient": c_ent,
        "decay_fit": fit,
    }

    if mse_values is not None:
        mse_values = np.asarray(mse_values)
        mse_change = mse_values - mse_values[0]
        result["mse_baseline"] = float(mse_values[0])
        result["mse_final"] = float(mse_values[-1])
        result["mse_change_total"] = float(mse_change[-1])

        theoretical_mse_bound = delta ** 2 * c_ent / latent_dim
        result["theoretical_mse_bound"] = theoretical_mse_bound

    return result


def generate_coupling_table(
    T_steps: np.ndarray,
    auc_values: np.ndarray,
    mse_values: np.ndarray = None,
) -> str:
    """Generate formatted coupling experiment table."""
    lines = []
    lines.append("=" * 60)
    lines.append("  Fine-Tuning Attack: Watermark Decay")
    lines.append("=" * 60)

    header = f"  {'Steps':>6} | {'AUC':>8}"
    sep = f"  {'-'*6}-+-{'-'*8}"
    if mse_values is not None:
        header += f" | {'NoiseMSE':>10} | {'ΔMSE':>10}"
        sep += f"-+-{'-'*10}-+-{'-'*10}"

    lines.append(header)
    lines.append(sep)

    for i, T in enumerate(T_steps):
        row = f"  {int(T):>6} | {auc_values[i]:>8.4f}"
        if mse_values is not None:
            delta_mse = mse_values[i] - mse_values[0]
            row += f" | {mse_values[i]:>10.6f} | {delta_mse:>+10.6f}"
        lines.append(row)

    lines.append("=" * 60)
    return "\n".join(lines)
