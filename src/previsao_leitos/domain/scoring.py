"""Primitivas puras de pontuação probabilística (Brier Skill Score e ECE).

Localizadas na camada de domínio para que tanto `demand` (calibração de surtos)
quanto `audit` (avaliação probabilística) dependam da mesma definição sem ciclo
entre pacotes.
"""

from __future__ import annotations

import numpy as np

from previsao_leitos.domain.exceptions import DataContractError


def expected_calibration_error(
    y_true_event: np.ndarray,
    pred_prob: np.ndarray,
    *,
    n_bins: int = 10,
) -> float:
    """Calcula Expected Calibration Error (ECE) em [0, 1] para probabilidades previstas."""
    y = np.asarray(y_true_event, dtype=np.float64)
    p = np.clip(np.asarray(pred_prob, dtype=np.float64), 0.0, 1.0)
    if len(y) == 0:
        raise DataContractError("Vetor vazio em expected_calibration_error.")

    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = float(len(y))
    for i in range(n_bins):
        if i == n_bins - 1:
            mask = (p >= edges[i]) & (p <= edges[i + 1])
        else:
            mask = (p >= edges[i]) & (p < edges[i + 1])
        count = int(np.sum(mask))
        if count > 0:
            ece += (count / n) * abs(float(np.mean(y[mask])) - float(np.mean(p[mask])))
    return float(ece)


def brier_skill_score(y_true_event: np.ndarray, pred_prob: np.ndarray) -> float:
    """Calcula Brier Skill Score (BSS = 1 - BS / BS_climatologia; >0 supera prevalência)."""
    y = np.asarray(y_true_event, dtype=np.float64)
    p = np.clip(np.asarray(pred_prob, dtype=np.float64), 0.0, 1.0)
    bs_model = float(np.mean((p - y) ** 2))
    prev = float(np.mean(y))
    bs_ref = float(np.mean((prev - y) ** 2))
    if bs_ref <= 1e-12:
        return 0.0
    return float(1.0 - (bs_model / bs_ref))
