"""Testes do pipeline treinado e da divisão de sessões."""

from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.dataset_split import ORDEM_EDA, dividir_sessoes
from src.model_trainer import avaliar_baseline, treinar_baseline


def test_pipeline_recarregado_preserva_probabilidades(
    tmp_path: Path, dados_validos: pd.DataFrame
) -> None:
    X = dados_validos.loc[:, list(ORDEM_EDA)]
    y = dados_validos["Revenue"].astype(int)
    pipeline = treinar_baseline(X, y)

    caminho = tmp_path / "baseline.joblib"
    joblib.dump(pipeline, caminho)
    recarregado = joblib.load(caminho)

    np.testing.assert_allclose(recarregado.predict_proba(X), pipeline.predict_proba(X))
    assert sum(map(sum, avaliar_baseline(recarregado, X, y)["matriz_confusao"])) == len(
        y
    )


def test_split_reproduzivel_mantem_perfis_juntos() -> None:
    X = pd.DataFrame({"perfil": np.repeat(np.arange(40), 2)})
    y = pd.Series(np.tile([0, 1], 40))

    dev, teste, estrategia = dividir_sessoes(X, y)
    dev_repetido, teste_repetido, _ = dividir_sessoes(X, y)

    assert estrategia == "stratified_group_kfold_fold_0"
    assert set(X.iloc[dev]["perfil"]).isdisjoint(X.iloc[teste]["perfil"])
    np.testing.assert_array_equal(dev, dev_repetido)
    np.testing.assert_array_equal(teste, teste_repetido)
