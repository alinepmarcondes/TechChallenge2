"""Proteções contra promoções de modelos inconsistentes."""

from pathlib import Path
from unittest.mock import Mock

import pandas as pd
import pytest
from mlflow import MlflowClient

from src.model_trainer import treinar_baseline
from src.register_model import _selecionar, _validar_run
from src.train import carregar_desenvolvimento


@pytest.fixture
def tabela() -> pd.DataFrame:
    """Dois candidatos empatados, com a mesma origem."""
    return pd.DataFrame(
        {
            "modelo": ["logistic_regression", "random_forest"],
            "run_id": ["a", "b"],
            "model_uri": ["models:/m-a", "models:/m-b"],
            "dataset_sha256": ["dados"] * 2,
            "folds_sha256": ["folds"] * 2,
            "cv_ap_media": [0.4] * 2,
        }
    )


def test_desempate_estavel(tabela: pd.DataFrame) -> None:
    assert _selecionar(tabela)["run_id"] == "a"
    assert _selecionar(tabela.iloc[::-1])["run_id"] == "b"


@pytest.mark.parametrize("campo", ["dataset_sha256", "folds_sha256"])
def test_hash_ausente_ou_divergente(tabela: pd.DataFrame, campo: str) -> None:
    with pytest.raises(ValueError, match="ausente"):
        _selecionar(tabela.assign(**{campo: None}))
    tabela.loc[1, campo] = "outro"
    with pytest.raises(ValueError, match="diferentes"):
        _selecionar(tabela)


@pytest.mark.parametrize(
    ("campo", "valor", "erro"),
    [
        ("status", "FAILED", "concluída"),
        ("cv_ap_media", 0.7, "AP"),
        ("cv_ap_media", float("nan"), "AP"),
        ("modelo", "outro", "Modelo"),
        ("dataset_sha256", "outro", "Tag"),
        ("folds_sha256", "outro", "Tag"),
        ("source_run_id", "b", "Artefato"),
    ],
)
def test_run_inconsistente(
    tabela: pd.DataFrame, campo: str, valor: str | float, erro: str
) -> None:
    client = Mock(spec=MlflowClient)
    run = client.get_run.return_value
    valores = {
        **tabela.iloc[0].to_dict(),
        "status": "FINISHED",
        "source_run_id": "a",
        campo: valor,
    }
    run.info.status = valores["status"]
    run.info.run_id = "a"
    run.data.metrics = run.data.tags = run.data.params = valores
    client.get_logged_model.return_value.source_run_id = valores["source_run_id"]
    with pytest.raises(ValueError, match=erro):
        _validar_run(client, tabela.iloc[0])


def test_modelo_desconhecido(dados_validos: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="Modelo desconhecido"):
        treinar_baseline(dados_validos, dados_validos["Revenue"], modelo="outro")


def test_particao_ausente(tmp_path: Path) -> None:
    (tmp_path / "split.json").write_text("{}")
    with pytest.raises(FileNotFoundError, match="desenvolvimento.joblib"):
        carregar_desenvolvimento(tmp_path)
