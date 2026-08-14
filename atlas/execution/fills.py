"""Fill probability and adverse-selection models."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FillModel:
    """
    P(Fill_{t:t+h} | X_t, p, q, queuePosition)
    """

    base_rate: float = 0.55
    queue_coef: float = 0.00005
    dist_coef: float = 80.0
    flow_coef: float = 0.15

    def fill_probability(
        self,
        distance_from_mid: float,
        mid: float,
        queue_ahead: float,
        ofi: float,
        imbalance: float,
        spread: float,
        volatility: float,
        side_sign: int,
        horizon_sec: float = 1.0,
    ) -> float:
        rel = abs(distance_from_mid) / max(mid, 1e-8)
        # Closer to mid → higher fill; more queue ahead → lower
        logit = (
            np.log(self.base_rate / (1 - self.base_rate))
            - self.dist_coef * rel
            - self.queue_coef * queue_ahead
            + self.flow_coef * side_sign * ofi / 100.0
            + 0.3 * side_sign * imbalance
            - 5.0 * (spread / max(mid, 1e-8))
            - 2.0 * volatility
            + 0.1 * np.log1p(horizon_sec)
        )
        return float(1.0 / (1.0 + np.exp(-logit)))

    def expected_fill_time(
        self,
        fill_prob: float,
        horizon_sec: float = 5.0,
    ) -> float:
        """Rough E[T_fill] under geometric arrival approximation."""
        p = np.clip(fill_prob, 1e-6, 1 - 1e-6)
        return float(min(horizon_sec, -np.log(0.5) * horizon_sec / max(-np.log(1 - p), 1e-6)))


@dataclass
class AdverseSelectionModel:
    """
    AS = E[m_{t+h} − p_fill | fill]
    For a buy, AS < 0 means picked off.
    """

    ofi_coef: float = 2e-4
    imbalance_coef: float = 5e-4
    vol_coef: float = 0.5

    def expected_adverse(
        self,
        side_sign: int,
        ofi: float,
        imbalance: float,
        volatility: float,
        spread: float,
        mid: float,
    ) -> float:
        # After a buy fill, adverse if mid falls; correlated with opposing flow
        move = (
            -side_sign * self.ofi_coef * ofi
            - side_sign * self.imbalance_coef * imbalance
            - self.vol_coef * volatility
        )
        # Scale to price units
        return float(move * mid - 0.25 * spread * side_sign)

    def passive_ev(
        self,
        alpha: float,
        rebate: float,
        fill_prob: float,
        adverse: float,
        side_sign: int,
    ) -> float:
        # Convert adverse (price) to return-ish using alpha units (approx)
        as_ret = adverse  # already mid-scaled move; treat as additive penalty in return space if small
        return fill_prob * (alpha + rebate - side_sign * as_ret)

    def aggressive_ev(
        self,
        alpha: float,
        spread_cost: float,
        impact: float,
        fees: float,
    ) -> float:
        return alpha - spread_cost - impact - fees

    def choose_style(
        self,
        alpha: float,
        side_sign: int,
        fill_prob: float,
        adverse: float,
        spread: float,
        mid: float,
        impact: float = 0.0,
        fees: float = 0.0,
        rebate: float = 0.0,
    ) -> str:
        spread_cost = 0.5 * spread / max(mid, 1e-8)
        ev_p = self.passive_ev(alpha, rebate, fill_prob, adverse / max(mid, 1e-8), side_sign)
        ev_a = self.aggressive_ev(alpha, spread_cost, impact, fees)
        return "passive" if ev_p >= ev_a else "aggressive"
