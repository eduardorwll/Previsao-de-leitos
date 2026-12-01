"""Política congelada de partições temporais e holdout (ADR-0003 / ADR-0011).

Fonte única de verdade para splits temporais, ano de holdout lacrado (`2026`)
e truncamento provisório de `2025` (`semana_epi <= 44`).
"""

from __future__ import annotations

from dataclasses import dataclass

PROVISIONAL_2025_MAX_WEEK: int = 44


@dataclass(frozen=True)
class SplitPolicy:
    """Política congelada de partições temporais (ADR-0003 / ADR-0011 Opção A)."""

    train_end_year: int = 2022
    cal_year: int = 2023
    dev_audit_year: int = 2024
    holdout_year: int = 2026


DEFAULT_SPLIT_POLICY = SplitPolicy()
