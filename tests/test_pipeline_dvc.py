"""Verifica a separação dos estágios e a compatibilidade da CLI original."""

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.dataset_split import ORDEM_EDA
from src.prepare_data import preparar_particoes, salvar_particoes
from src.train import executar_treinamento


def test_particoes_preservam_perfis_e_tipos(
    tmp_path: Path, dados_validos: pd.DataFrame
) -> None:
    dados = pd.concat([dados_validos] * 30, ignore_index=True)
    dados["ProductRelated_Duration"] = np.repeat(np.arange(45, dtype=float), 2)
    caminho = tmp_path / "sessoes.csv"
    dados.to_csv(caminho, index=False)
    dev, teste, metadados = preparar_particoes(caminho)
    saida = tmp_path / "processados"
    salvar_particoes(caminho, saida)

    assert_frame_equal(joblib.load(saida / "desenvolvimento.joblib"), dev)
    assert_frame_equal(joblib.load(saida / "teste.joblib"), teste)
    assert len(dev) + len(teste) == len(dados)
    assert set(metadados["posicoes"]["desenvolvimento"]).isdisjoint(
        metadados["posicoes"]["teste"]
    )
    grupos_dev = pd.util.hash_pandas_object(dev[list(ORDEM_EDA)], index=False)
    grupos_teste = pd.util.hash_pandas_object(teste[list(ORDEM_EDA)], index=False)
    assert set(grupos_dev).isdisjoint(grupos_teste)


def test_treinamento_salva_modelo_sem_avaliar_teste(
    tmp_path: Path, dados_validos: pd.DataFrame
) -> None:
    dados = pd.concat([dados_validos] * 30, ignore_index=True)
    dados["ProductRelated_Duration"] = np.arange(len(dados), dtype=float)
    caminho = tmp_path / "sessoes.csv"
    dados.to_csv(caminho, index=False)
    dev, _, metadados = preparar_particoes(caminho)
    saida = tmp_path / "modelo"

    relatorio = executar_treinamento(dev, metadados, saida)

    assert "metricas_teste" not in relatorio
    assert len(relatorio["validacao"]["average_precision_por_fold"]) == 5
    assert json.loads((saida / "metricas.json").read_text()) == relatorio
    modelo = joblib.load(saida / "baseline.joblib")
    probabilidades = modelo.predict_proba(dev[list(ORDEM_EDA)])
    np.testing.assert_allclose(probabilidades.sum(axis=1), 1)
