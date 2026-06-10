"""
Stackelberg Game Solver for Optimal Watermark Strength
=======================================================

Models the watermark-attacker interaction as a Stackelberg game:
  Leader  (Defender): chooses injection strength ρ
  Follower (Attacker): chooses attack strategy a ∈ A

The defender commits to ρ first; the attacker best-responds.
We solve for ρ* = argmax_ρ min_a detection_power(ρ, a).

Attack model:
  Each attack a reduces the cross-band correlation by factor γ(a) ∈ [0,1]
  and increases FID by Δ_FID(a) ≥ 0.

Detection power (CLT approximation):
  P_detect(ρ, a) = Φ(γ(a)·ρ·√(M·N)/σ_g − z_α)

Quality constraint:
  PSNR(ρ) ≥ τ_psnr   ⟺   ρ ≤ ρ_max(τ_psnr)

References:
  von Stackelberg. "Marktform und Gleichgewicht." 1934.
  Sion. "On General Minimax Theorems." Pacific J. Math. 1958.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy import stats as sp_stats


@dataclass
class AttackProfile:
    """Characterizes a single attack strategy."""
    name: str
    gamma: float       # correlation retention factor ∈ [0, 1]
    fid_increase: float  # expected FID increase
    psnr_decrease: float  # expected PSNR decrease on outputs


# Pre-defined attack library based on empirical observations
DEFAULT_ATTACKS = [
    AttackProfile("no_attack", gamma=1.0, fid_increase=0.0, psnr_decrease=0.0),
    AttackProfile("gaussian_noise_001", gamma=0.95, fid_increase=2.0, psnr_decrease=1.0),
    AttackProfile("gaussian_noise_005", gamma=0.80, fid_increase=8.0, psnr_decrease=5.0),
    AttackProfile("gaussian_noise_01",  gamma=0.60, fid_increase=20.0, psnr_decrease=10.0),
    AttackProfile("jpeg_90", gamma=0.92, fid_increase=1.5, psnr_decrease=0.5),
    AttackProfile("jpeg_75", gamma=0.80, fid_increase=5.0, psnr_decrease=3.0),
    AttackProfile("jpeg_50", gamma=0.60, fid_increase=12.0, psnr_decrease=8.0),
    AttackProfile("resize_0.5", gamma=0.70, fid_increase=10.0, psnr_decrease=6.0),
    AttackProfile("fine_tune_clean_10ep", gamma=0.85, fid_increase=3.0, psnr_decrease=0.0),
    AttackProfile("fine_tune_clean_50ep", gamma=0.60, fid_increase=5.0, psnr_decrease=0.0),
    AttackProfile("distillation", gamma=0.50, fid_increase=8.0, psnr_decrease=2.0),
]


class StackelbergSolver:
    """
    Solve for the optimal watermark strength ρ* under worst-case attack.

    Usage:
        solver = StackelbergSolver(M=6, N=200, sigma_g=0.3)
        result = solver.solve()
        print(f"Optimal ρ = {result['optimal_rho']:.4f}")
    """

    def __init__(
        self,
        M: int = 6,
        N: int = 200,
        sigma_g: float = 0.3,
        alpha: float = 0.01,
        attacks: List[AttackProfile] = None,
        psnr_budget: float = 35.0,
        avg_perceptual: float = 0.04,
    ):
        self.M = M
        self.N = N
        self.sigma_g = sigma_g
        self.alpha = alpha
        self.attacks = attacks or DEFAULT_ATTACKS
        self.psnr_budget = psnr_budget
        self.avg_perceptual = avg_perceptual

    def _detection_power(self, rho: float, attack: AttackProfile) -> float:
        """
        P_detect = Φ(γ · ρ · √(M·N) / σ_g − z_α)
        """
        z_alpha = float(sp_stats.norm.ppf(1 - self.alpha))
        effective_snr = attack.gamma * rho * np.sqrt(self.M * self.N) / self.sigma_g
        return float(sp_stats.norm.cdf(effective_snr - z_alpha))

    def _rho_max(self) -> float:
        """Max ρ satisfying the PSNR budget."""
        mse_budget = 4.0 / (10 ** (self.psnr_budget / 10))
        rho_sq = mse_budget / (self.M * self.avg_perceptual + 1e-12)
        return float(np.sqrt(max(rho_sq, 0)))

    def solve(self, n_grid: int = 200) -> Dict[str, Any]:
        """
        Solve the Stackelberg game via grid search.

        Returns dict with optimal_rho, detection curves, and tradeoff data.
        """
        rho_max = self._rho_max()
        rho_grid = np.linspace(0.001, rho_max, n_grid)

        worst_case_power = np.zeros(n_grid)
        worst_attack_idx = np.zeros(n_grid, dtype=int)

        for i, rho in enumerate(rho_grid):
            powers = [self._detection_power(rho, a) for a in self.attacks]
            worst_case_power[i] = min(powers)
            worst_attack_idx[i] = int(np.argmin(powers))

        best_idx = int(np.argmax(worst_case_power))
        optimal_rho = float(rho_grid[best_idx])

        tradeoff_curves = {}
        for attack in self.attacks:
            powers = [self._detection_power(rho, attack) for rho in rho_grid]
            tradeoff_curves[attack.name] = {
                "rho": rho_grid.tolist(),
                "power": powers,
                "gamma": attack.gamma,
                "fid_increase": attack.fid_increase,
            }

        psnr_at_optimal = 10 * np.log10(
            4.0 / (self.M * self.avg_perceptual * optimal_rho ** 2 + 1e-12)
        )

        return {
            "optimal_rho": optimal_rho,
            "rho_max": rho_max,
            "worst_case_power_at_optimal": float(worst_case_power[best_idx]),
            "worst_attack_at_optimal": self.attacks[worst_attack_idx[best_idx]].name,
            "psnr_at_optimal": float(psnr_at_optimal),
            "tradeoff_curves": tradeoff_curves,
            "game_params": {
                "M": self.M, "N": self.N, "sigma_g": self.sigma_g,
                "alpha": self.alpha, "psnr_budget": self.psnr_budget,
            },
        }

    def attack_tradeoff_table(self, rho: float) -> List[Dict[str, Any]]:
        """
        For a given ρ, show detection power under each attack.
        Demonstrates the impossible triangle.
        """
        rows = []
        for a in self.attacks:
            power = self._detection_power(rho, a)
            rows.append({
                "attack": a.name,
                "gamma": a.gamma,
                "detection_power": power,
                "fid_increase": a.fid_increase,
                "psnr_decrease": a.psnr_decrease,
            })
        return rows
