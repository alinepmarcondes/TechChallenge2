"""Integração de tracking, comparação e Registry com SQLite temporário."""

import json
from pathlib import Path

import joblib
import mlflow.pyfunc
import numpy as np
import pandas as pd
import pytest
from mlflow import MlflowClient

from src.compare_models import comparar
from src.dataset_split import ORDEM_EDA
from src.register_model import registrar
from src.train import criar_folds, executar_treinamento


def test_comparacao_e_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dados_validos: pd.DataFrame
) -> None:
    """Verifica duas runs, folds compartilhados e inferência pelo Registry."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"sqlite:///{tmp_path / 'tracking.db'}")
    monkeypatch.setenv("MLFLOW_EXPERIMENT_NAME", "teste-integracao")
    dados = pd.concat([dados_validos] * 30, ignore_index=True)
    dados["ProductRelated_Duration"] = np.arange(len(dados), dtype=float)
    atributos = list(ORDEM_EDA)
    dados["Revenue"] = dados["Revenue"].astype(int)
    pasta_dados = tmp_path / "processed"
    pasta_dados.mkdir()
    joblib.dump(dados, pasta_dados / "desenvolvimento.joblib")
    metadados = {
        "dataset_sha256": "dataset-sintetico",
        "semente": 42,
        "estrategia_split": "teste_sintetico",
        "atributos": atributos,
        "excluidas": ["PageValues"],
    }
    (pasta_dados / "split.json").write_text(json.dumps(metadados))
    saida = tmp_path / "comparacao"

    tabela = comparar(pasta_dados, saida)

    assert len(tabela) == 2
    assert tabela["folds_sha256"].nunique() == 1
    client = MlflowClient()
    for run_id in tabela["run_id"]:
        run = client.get_run(run_id)
        assert run.info.status == "FINISHED"
        assert 0 <= run.data.metrics["cv_ap_media"] <= 1
        assert run.data.tags["dataset_sha256"] == "dataset-sintetico"
    resultado = registrar(
        saida / "comparacao.csv", "modelo-teste", tmp_path / "registro.json"
    )
    versao = client.get_model_version_by_alias("modelo-teste", "champion")
    assert versao.version == resultado["versao"]
    modelo = mlflow.pyfunc.load_model("models:/modelo-teste@champion")
    amostra = dados[atributos].head()
    probabilidades = modelo.predict(amostra)
    assert probabilidades.shape == (len(amostra), 2)
    np.testing.assert_allclose(probabilidades.sum(axis=1), 1)
    assert not (pasta_dados / "teste.joblib").exists()


def test_folds_preservam_grupos() -> None:
    """Perfis iguais permanecem juntos na validação cruzada."""
    X = pd.DataFrame({"perfil": np.repeat(np.arange(30), 2)})
    y = pd.Series(np.tile([0, 1], 30))
    estrategia, folds = criar_folds(X, y, 42)

    assert estrategia == "StratifiedGroupKFold"
    for treino, validacao in folds:
        assert set(X.iloc[treino]["perfil"]).isdisjoint(X.iloc[validacao]["perfil"])


def test_chamada_original_funciona_sem_servidor(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, dados_validos: pd.DataFrame
) -> None:
    """A chamada utilizada por src.main preserva o funcionamento sem tracking."""
    monkeypatch.setenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:1")
    dados = pd.concat([dados_validos] * 30, ignore_index=True)
    dados["ProductRelated_Duration"] = np.arange(len(dados), dtype=float)
    dados["Revenue"] = dados["Revenue"].astype(int)
    metadados = {
        "dataset_sha256": "teste",
        "semente": 42,
        "estrategia_split": "sintetico",
        "atributos": list(ORDEM_EDA),
    }

    relatorio = executar_treinamento(dados, metadados, tmp_path / "baseline")

    assert "mlflow" not in relatorio
    assert relatorio["modelo"] == "logistic_regression"
    assert (tmp_path / "baseline" / "baseline.joblib").is_file()
