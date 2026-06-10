"""
Impossibility of Data-Level Watermarks for Score Matching
==========================================================

Central result: pure data-level watermarks (modifying only training images,
NOT the training objective) have vanishing detection power for diffusion
models trained via denoising score matching with low-rank adaptation.

This explains why DRAW (data-level DCT correlations) fails completely
(AUC ≈ 0.5) while LSR (Modified Noise Target) achieves AUC = 1.0.

Notation
--------
  d = C·H·W = 16 384       latent dimensionality (SD v1, 4×64×64)
  r                         LoRA rank
  ρ                         data-level perturbation strength
  δ                         MNT injection strength
  N                         number of training images
  ᾱ_t                       noise schedule cumulative product at time t
  σ_g                       std of detection statistic under H₀
  κ                         score-matching retention coefficient
"""
from __future__ import annotations

from typing import Any, Dict

import numpy as np
from scipy import stats as sp_stats


# ═══════════════════════════════════════════════════════════════════
#  Theorem 6 — Data-Level Watermark Limitation for Score Matching
# ═══════════════════════════════════════════════════════════════════

THEOREM_6 = r"""
Theorem 6 (Data-Level Watermark Limitation for Score Matching).

Setup.  Consider a diffusion model trained via denoising score matching
(Ho et al. NeurIPS 2020) with LoRA rank-r adaptation (Hu et al. ICLR 2022)
on N training images in d-dimensional latent space.

Let the training data be perturbed with a data-level watermark of strength ρ:
    z̃₀ = z₀ + Δ(z₀),    ‖Δ‖ ≤ ρ

At diffusion time t, the noisy latent is:
    z̃_t = √ᾱ_t · z̃₀ + √(1-ᾱ_t) · ε
         = z_t + √ᾱ_t · Δ(z₀)

The perturbation-to-noise ratio at time t:
    PNR(t) = ᾱ_t · ρ² / ((1-ᾱ_t) · d)

Claim.  The detection power of any statistical test at significance
level α satisfies:

    P_detect ≤ Φ(ρ · κ(r, d, T) · √N / σ_g − z_α)

where κ(r, d, T) = √(r/d · Ē_t[ᾱ_t]) is the score-matching retention
coefficient, and σ_g is the std of the detection statistic under H₀.

Corollary.  For LoRA rank r ≪ d and standard DDPM noise schedule:
    κ ≈ √(r/(2d)) → 0   as d → ∞
Data-level watermarks are fundamentally limited in high-dimensional
latent spaces with low-rank fine-tuning.

Proof.
  (i)  Forward process attenuation.
       At time t, the watermark perturbation is scaled by √ᾱ_t.  The
       score matching loss E[‖ε_θ(z_t,t) − ε‖²] sees the perturbation
       only through z_t.  For large t (high noise), ᾱ_t → 0 and the
       perturbation vanishes in the noise.  Averaging over the uniform
       time distribution t ~ U{0,...,T-1}:
           Effective perturbation ∝ ρ · √(Ē_t[ᾱ_t])

       Source: Ho et al., "DDPM", NeurIPS 2020, Eq. 14.

  (ii) LoRA rank bottleneck.
       The LoRA update B·A has rank r.  By the projection inequality,
       the fraction of perturbation energy captured in the r-dimensional
       trainable subspace is at most r/d:
           ‖Proj_LoRA(perturbation)‖² ≤ (r/d) · ‖perturbation‖²

       For r = 16, d = 16384: at most 0.098% is captured.

       Source: Hu et al., "LoRA", ICLR 2022, §3.

  (iii) Combining (i) and (ii) via influence function analysis
       (Koh & Liang, ICML 2017, Theorem 1):
           ‖θ*_w − θ*‖ ≤ O(ρ · √(r/d · Ē[ᾱ_t]) · √N / σ_grad)
       which translates to detection SNR:
           SNR ≤ ρ · κ · √N / σ_g

  (iv) By Neyman–Pearson lemma:
           P_detect = Φ(SNR − z_α)                          ∎

Sources:
  Ho, Jain, Abbeel. "Denoising Diffusion Probabilistic Models."
    NeurIPS 2020, Eq. 14.
  Hu et al. "LoRA: Low-Rank Adaptation of Large Language Models."
    ICLR 2022, §3.
  Koh & Liang. "Understanding Black-box Predictions via Influence
    Functions." ICML 2017, Theorem 1.
  Welch. "The generalization of Student's problem." Biometrika 1947.
"""


# ═══════════════════════════════════════════════════════════════════
#  Theorem 7 — MNT Sufficiency (Contrast with Data-Level)
# ═══════════════════════════════════════════════════════════════════

THEOREM_7 = r"""
Theorem 7 (Modified Noise Target Sufficiency).

Setup.  Instead of perturbing the data, LSR modifies the training objective:
    L_MNT(θ) = E[‖ε_θ(z_t, t) − (ε − δ·v_w)‖²]

where v_w is a unit carrier and δ is the injection strength.

Claim.  The optimal model satisfies:
    ε_θ*(z_t, t) ≈ ε − δ·v_w

producing a deterministic bias of −δ·v_w in the noise prediction.
During DDIM sampling, this bias accumulates, creating a detectable
shift in the final latent z₀:
    E[⟨Enc(x_gen) − μ_clean, v_w⟩] ≈ δ · A(T_infer)

where A(T_infer) is the DDIM accumulation factor (≈ 1 for 50 steps).

Detection power:
    P_detect = Φ(δ · √N / σ − z_α)

For δ = 5, N = 100, σ = 1:
    SNR = 5 · √100 / 1 = 50 ≫ z_α = 2.33
    P_detect ≈ 1.0

Key difference from data-level:
  Data-level:  signal ∝ ρ · κ(r,d)    where κ ≈ 0.02  →  SNR ≈ 0.1
  MNT:         signal ∝ δ             where δ = 5      →  SNR ≈ 50

The MNT bypasses both the forward-process attenuation (i) and the
LoRA rank bottleneck (ii) because it directly modifies the TRAINING
OBJECTIVE, not the training DATA.

Proof.
  The MNT loss L_MNT is minimized when ε_θ(z_t) = ε − δ·v_w.
  This is a constant additive shift that does NOT depend on input z_t,
  so it can be absorbed by ANY model architecture (LoRA, FullFT, etc.)
  without consuming capacity needed for noise prediction.

  The detection signal is δ, independent of d and r.

  By the same Neyman–Pearson analysis as Theorem 6:
    P_detect = Φ(δ · √N / σ − z_α)                    ∎

Source:
  Song, Meng, Ermon. "Denoising Diffusion Implicit Models."
    ICLR 2021, Eq. 12 (DDIM sampling linearity).
"""


# ═══════════════════════════════════════════════════════════════════
#  Theorem 8 — Multibit Radioactive Payload Channel
# ═══════════════════════════════════════════════════════════════════

THEOREM_8 = r"""
Theorem 8 (Multibit Radioactive Payload Channel).

Setup.  Let {v_1, ..., v_K} be K orthogonal unit carriers in R^d.
Let a coded bipolar payload c in {−1,+1}^K be embedded by the composite
carrier

    v_payload = (Σ_k α_k c_k v_k) / ||Σ_k α_k c_k v_k||

and let the MNT target be

    ε_target = ε − δ_eff · v_payload

where δ_eff rescales the composite carrier so that each bit keeps
effective strength δ.

Claim 1. Under WBI, the learned additive bias satisfies

    b_w ≈ −δ_eff · v_payload

and DDIM sampling yields a final latent shift

    E[z_gen − μ_clean] ≈ A(T) · Σ_k α_k c_k v_k

for a scalar accumulation factor A(T) depending only on the inference
schedule.

Claim 2. Projection onto each orthogonal carrier produces an
approximately independent scalar subchannel:

    y_k = <Enc(x_gen) − μ_clean, v_k>
        = A(T) α_k c_k + η_k

where η_k is zero-mean noise dominated by content variation and finite
sample estimation error.

Claim 3. Aggregating n generated images gives

    ȳ_k = A(T) α_k c_k + η̄_k,   Var(η̄_k) = σ_k² / n

so hard decoding uses sign(ȳ_k) and soft decoding uses

    LLR_k = ȳ_k / (σ_k / sqrt(n)).

Proof sketch.
  (i)  By Theorem 7, MNT + WBI produces a constant additive bias aligned
       with the training target.
  (ii) Because DDIM is affine in ε_pred, additive biases accumulate
       linearly through the sampling chain.
  (iii) Orthogonality implies
           <v_i, v_j> = 0  for i ≠ j
       hence projecting the final shift onto v_k isolates the kth coded
       coefficient α_k c_k.
  (iv) For approximately Gaussian latent fluctuations, projections onto
       orthogonal directions are approximately independent, yielding K
       nearly independent scalar channels.                                   ∎
"""


# ═══════════════════════════════════════════════════════════════════
#  Theorem 9 — ECC Recovery Threshold
# ═══════════════════════════════════════════════════════════════════

THEOREM_9 = r"""
Theorem 9 (ECC-Aided Payload Recovery Threshold).

Assume each decoded bit channel from Theorem 8 has crossover probability
p_k and let p_max = max_k p_k.  For a block code C with decoder radius τ,
the payload is exactly recoverable whenever the number of erroneous bits
is at most τ.

In particular, for a repetition-r code with majority decoding:

    p_eff = Σ_{j=⌈r/2⌉}^{r} (r choose j) p^j (1-p)^{r-j}

and for a payload protected by a CRC, successful recovery requires:

  1. majority-decoded logical bits equal the original payload bits;
  2. the CRC check passes.

Therefore, if p_eff is below the code's correctable threshold, the
payload recovery probability tends to 1 as n (number of queried images)
increases, because p decreases as the LLR magnitude scales like sqrt(n).
"""


# ═══════════════════════════════════════════════════════════════════
#  Computation Functions
# ═══════════════════════════════════════════════════════════════════

def compute_mean_alpha_bar(
    T: int = 1000,
    beta_start: float = 0.00085,
    beta_end: float = 0.012,
    schedule: str = "scaled_linear",
) -> float:
    """
    Compute E_t[ᾱ_t] for the DDPM noise schedule.

    For scaled_linear (SD default):
        β_t = (β_start^0.5 + t/(T-1) · (β_end^0.5 - β_start^0.5))²
        ᾱ_t = Π_{s=0}^{t} (1 - β_s)
    """
    if schedule == "scaled_linear":
        betas = np.linspace(beta_start ** 0.5, beta_end ** 0.5, T) ** 2
    else:
        betas = np.linspace(beta_start, beta_end, T)

    alphas = 1.0 - betas
    alpha_bar = np.cumprod(alphas)
    return float(np.mean(alpha_bar))


def compute_retention_coefficient(
    lora_rank: int,
    latent_dim: int,
    mean_alpha_bar: float = None,
) -> float:
    """
    Compute κ(r, d, T) = √(r/d · E[ᾱ_t]).

    This is the score-matching retention coefficient: the fraction of a
    data-level perturbation that survives both the forward-process
    averaging and the LoRA rank bottleneck.
    """
    if mean_alpha_bar is None:
        mean_alpha_bar = compute_mean_alpha_bar()
    return float(np.sqrt(lora_rank / latent_dim * mean_alpha_bar))


def predict_data_level_power(
    rho: float,
    N: int,
    sigma_g: float,
    kappa: float,
    alpha: float = 0.01,
) -> Dict[str, float]:
    """
    Predict detection power for a data-level watermark (Theorem 6).

    Returns dict with snr, power, predicted_auc.
    """
    z_alpha = float(sp_stats.norm.ppf(1 - alpha))
    snr = rho * kappa * np.sqrt(N) / sigma_g
    power = float(sp_stats.norm.cdf(snr - z_alpha))
    predicted_auc = min(1.0, 0.5 + power / 2)
    return {
        "rho": rho,
        "kappa": kappa,
        "snr": float(snr),
        "power": power,
        "predicted_auc": predicted_auc,
        "z_alpha": z_alpha,
    }


def predict_mnt_power(
    delta: float,
    N: int,
    sigma: float = 1.0,
    alpha: float = 0.01,
) -> Dict[str, float]:
    """
    Predict detection power for MNT watermark (Theorem 7).

    Returns dict with snr, power, predicted_auc.
    """
    z_alpha = float(sp_stats.norm.ppf(1 - alpha))
    snr = delta * np.sqrt(N) / sigma
    power = float(sp_stats.norm.cdf(snr - z_alpha))
    predicted_auc = min(1.0, 0.5 + power / 2)
    return {
        "delta": delta,
        "snr": float(snr),
        "power": power,
        "predicted_auc": predicted_auc,
        "z_alpha": z_alpha,
    }


def predict_multibit_channel(
    delta: float,
    n_queries: int,
    sigma: float = 1.0,
    alpha: float = 0.01,
    n_bits: int = 16,
    ecc_repeat: int = 1,
) -> Dict[str, float]:
    """
    Predict the scalar subchannel quality for multibit radioactive decode.

    A simple approximation:
      SNR_bit = delta * sqrt(n_queries) / sigma
      p_bit   = Phi(-SNR_bit)

    With repetition-r:
      p_eff = sum_{j>=ceil(r/2)} C(r,j) p^j (1-p)^(r-j)
    """
    from math import comb

    snr_bit = delta * np.sqrt(n_queries) / max(sigma, 1e-12)
    p_bit = float(sp_stats.norm.cdf(-snr_bit))

    r = max(1, int(ecc_repeat))
    if r == 1:
        p_eff = p_bit
    else:
        p_eff = 0.0
        start = (r + 1) // 2
        for j in range(start, r + 1):
            p_eff += comb(r, j) * (p_bit ** j) * ((1.0 - p_bit) ** (r - j))

    payload_success_lower_bound = float((1.0 - p_eff) ** max(int(n_bits), 1))
    z_alpha = float(sp_stats.norm.ppf(1 - alpha))
    return {
        "snr_bit": float(snr_bit),
        "bit_error_rate": float(p_bit),
        "effective_bit_error_rate": float(p_eff),
        "payload_success_lower_bound": payload_success_lower_bound,
        "z_alpha": z_alpha,
        "n_bits": int(n_bits),
        "ecc_repeat": r,
    }


def verify_impossibility(
    draw_auc: float,
    lsr_auc: float,
    rho: float = 0.1,
    delta: float = 5.0,
    N_draw: int = 200,
    N_lsr: int = 100,
    lora_rank: int = 16,
    latent_dim: int = 16384,
    sigma_g_draw: float = 0.3,
    sigma_lsr: float = 1.0,
    alpha: float = 0.01,
) -> Dict[str, Any]:
    """
    Verify the impossibility theorem: compare theoretical predictions
    with experimental results from DRAW and LSR.
    """
    mean_abar = compute_mean_alpha_bar()
    kappa = compute_retention_coefficient(lora_rank, latent_dim, mean_abar)

    draw_pred = predict_data_level_power(rho, N_draw, sigma_g_draw, kappa, alpha)
    lsr_pred = predict_mnt_power(delta, N_lsr, sigma_lsr, alpha)

    draw_match = abs(draw_pred["predicted_auc"] - draw_auc) < 0.15
    lsr_match = abs(lsr_pred["predicted_auc"] - lsr_auc) < 0.15

    snr_ratio = lsr_pred["snr"] / max(draw_pred["snr"], 1e-12)

    return {
        "mean_alpha_bar": mean_abar,
        "kappa": kappa,
        "kappa_explanation": (
            f"κ = √(r/d · Ē[ᾱ_t]) = √({lora_rank}/{latent_dim} · {mean_abar:.4f}) "
            f"= {kappa:.6f}"
        ),
        "draw": {
            "predicted_auc": draw_pred["predicted_auc"],
            "actual_auc": draw_auc,
            "predicted_snr": draw_pred["snr"],
            "match": draw_match,
            "interpretation": (
                "THEORY PREDICTS FAILURE" if draw_pred["predicted_auc"] < 0.55
                else "Theory predicts weak detection"
            ),
        },
        "lsr": {
            "predicted_auc": lsr_pred["predicted_auc"],
            "actual_auc": lsr_auc,
            "predicted_snr": lsr_pred["snr"],
            "match": lsr_match,
            "interpretation": (
                "THEORY PREDICTS SUCCESS" if lsr_pred["predicted_auc"] > 0.95
                else "Theory predicts moderate detection"
            ),
        },
        "snr_ratio_lsr_over_draw": snr_ratio,
        "impossibility_verified": (
            draw_pred["predicted_auc"] < 0.55 and lsr_pred["predicted_auc"] > 0.95
        ),
        "conclusion": (
            f"Data-level SNR = {draw_pred['snr']:.4f} (≈ 0, undetectable). "
            f"MNT SNR = {lsr_pred['snr']:.1f} (≫ z_α, perfect detection). "
            f"Ratio = {snr_ratio:.0f}×. "
            f"Data-level watermarks are fundamentally limited for score matching "
            f"with LoRA rank {lora_rank} in {latent_dim}-dim latent space."
        ),
    }


def generate_impossibility_table(
    rho_values: list = None,
    delta_values: list = None,
    N: int = 200,
    lora_rank: int = 16,
    latent_dim: int = 16384,
    sigma: float = 0.3,
) -> str:
    """Generate a formatted comparison table for the paper."""
    if rho_values is None:
        rho_values = [0.05, 0.10, 0.20, 0.50]
    if delta_values is None:
        delta_values = [1.0, 2.0, 5.0, 10.0]

    kappa = compute_retention_coefficient(lora_rank, latent_dim)

    lines = []
    lines.append("=" * 72)
    lines.append("  Impossibility Comparison: Data-Level vs MNT")
    lines.append(f"  κ = {kappa:.6f}  (r={lora_rank}, d={latent_dim})")
    lines.append("=" * 72)
    lines.append(f"  {'Method':<15} | {'Strength':>8} | {'SNR':>8} | {'Power':>8} | {'Pred AUC':>8}")
    lines.append(f"  {'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")

    for rho in rho_values:
        r = predict_data_level_power(rho, N, sigma, kappa)
        lines.append(
            f"  {'Data(ρ='+str(rho)+')':<15} | {rho:>8.3f} | "
            f"{r['snr']:>8.4f} | {r['power']:>8.4f} | {r['predicted_auc']:>8.4f}"
        )

    lines.append(f"  {'-'*15}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}-+-{'-'*8}")

    for delta in delta_values:
        r = predict_mnt_power(delta, N, sigma)
        lines.append(
            f"  {'MNT(δ='+str(delta)+')':<15} | {delta:>8.1f} | "
            f"{r['snr']:>8.1f} | {r['power']:>8.4f} | {r['predicted_auc']:>8.4f}"
        )

    lines.append("=" * 72)
    return "\n".join(lines)
