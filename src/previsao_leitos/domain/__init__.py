"""Camada de domínio: tipos nominais validados na fronteira e hierarquia única de exceções."""

from previsao_leitos.domain.exceptions import (
    ConfigurationError,
    DataContractError,
    LeakageViolationError,
    PrevisaoLeitosError,
    SourceUnavailableError,
)
from previsao_leitos.domain.scoring import (
    brier_skill_score,
    expected_calibration_error,
)
from previsao_leitos.domain.splits import (
    DEFAULT_SPLIT_POLICY,
    PROVISIONAL_2025_MAX_WEEK,
    SplitPolicy,
)
from previsao_leitos.domain.types import (
    UF_CODE_TO_SIGLA,
    CodigoCNES,
    CodigoMunicipioIBGE,
    CodigoUF,
    CompetenciaMensal,
    parse_codigo_cnes,
    parse_codigo_municipio_ibge,
    parse_codigo_uf,
    parse_competencia_mensal,
)

__all__ = [
    "DEFAULT_SPLIT_POLICY",
    "PROVISIONAL_2025_MAX_WEEK",
    "UF_CODE_TO_SIGLA",
    "CodigoCNES",
    "CodigoMunicipioIBGE",
    "CodigoUF",
    "CompetenciaMensal",
    "ConfigurationError",
    "DataContractError",
    "LeakageViolationError",
    "PrevisaoLeitosError",
    "SourceUnavailableError",
    "SplitPolicy",
    "brier_skill_score",
    "expected_calibration_error",
    "parse_codigo_cnes",
    "parse_codigo_municipio_ibge",
    "parse_codigo_uf",
    "parse_competencia_mensal",
]
