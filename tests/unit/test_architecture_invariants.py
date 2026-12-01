"""Testes de invariantes arquiteturais (DAG acíclico, lazy-torch C-07, fonte única de verdade)."""

from __future__ import annotations

import ast
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

from previsao_leitos.audit.metrics import brier_skill_score, expected_calibration_error
from previsao_leitos.domain import (
    PROVISIONAL_2025_MAX_WEEK,
    UF_CODE_TO_SIGLA,
    SplitPolicy,
)
from previsao_leitos.domain.scoring import (
    brier_skill_score as domain_bss,
)
from previsao_leitos.domain.scoring import (
    expected_calibration_error as domain_ece,
)
from previsao_leitos.geo import RS_BASIN_EDGES, RS_BASIN_WEIGHTED_EDGES
from previsao_leitos.geo import SplitPolicy as GeoSplitPolicy
from previsao_leitos.ingestion.ports import UF_CODE_TO_SIGLA as INGESTION_UF_MAP

_SRC_ROOT = Path(__file__).resolve().parents[2] / "src" / "previsao_leitos"


def test_package_dependency_graph_is_acyclic_and_domain_is_leaf() -> None:
    """Garante ausência de ciclo `demand <-> audit` e que `domain` não importa pacotes irmãos."""
    pkg_edges: dict[str, set[str]] = defaultdict(set)
    for py_file in sorted(_SRC_ROOT.rglob("*.py")):
        rel = py_file.relative_to(_SRC_ROOT)
        pkg = rel.parts[0] if len(rel.parts) > 1 else "__root__"
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module
                and node.module.startswith("previsao_leitos.")
            ):
                target_pkg = node.module.removeprefix("previsao_leitos.").split(".")[0]
                if target_pkg != pkg:
                    pkg_edges[pkg].add(target_pkg)

    assert "audit" not in pkg_edges["demand"], f"Ciclo demand -> audit reintroduzido: {pkg_edges}"
    assert pkg_edges["domain"] == set(), f"domain deve ser folha do DAG: {pkg_edges['domain']}"


def test_c07_hydrology_device_import_does_not_load_torch() -> None:
    """Garante contrato C-07: importar `hydrology.device` não carrega `torch` nem `lightning`."""
    probe = (
        "import sys; "
        "import previsao_leitos.hydrology.device; "
        "assert 'torch' not in sys.modules, 'torch carregado indevidamente'; "
        "assert 'lightning' not in sys.modules, 'lightning carregado indevidamente'"
    )
    proc = subprocess.run(  # noqa: S603 - comando fixo em teste de isolamento de import
        [sys.executable, "-c", probe],
        check=False,
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 0, f"Falha C-07 lazy-torch: {proc.stderr}"


def test_single_source_of_truth_invariants() -> None:
    """Garante fontes únicas para SplitPolicy, UFs, bacias RS e scoring probabilístico."""
    assert GeoSplitPolicy is SplitPolicy
    assert SplitPolicy().holdout_year == 2026
    assert PROVISIONAL_2025_MAX_WEEK == 44
    assert INGESTION_UF_MAP is UF_CODE_TO_SIGLA
    assert brier_skill_score is domain_bss
    assert expected_calibration_error is domain_ece
    assert tuple((e.src, e.dst) for e in RS_BASIN_WEIGHTED_EDGES) == RS_BASIN_EDGES
    assert ("taquari_antas", "guaiba_capital") in RS_BASIN_EDGES
