"""Testes do comportamento do pré-processamento em treino e previsão."""

import numpy as np
import pandas as pd
from pandas.testing import assert_frame_equal

from src.data_validation import COLUNAS_ATRIBUTOS
from src.preprocessing import criar_preprocessador


def como_array(matriz: object) -> np.ndarray:
    """Converte saída densa ou esparsa para comparação nos testes."""
    if hasattr(matriz, "toarray"):
        return matriz.toarray()
    return np.asarray(matriz)


def test_processar_categoria_desconhecida(dados_validos: pd.DataFrame) -> None:
    treino = dados_validos[COLUNAS_ATRIBUTOS].copy()
    previsao = treino.iloc[[0]].copy()
    previsao["Month"] = "CATEGORIA_NOVA"
    previsao["Browser"] = 999
    preprocessador = criar_preprocessador()
    transformado_treino = preprocessador.fit_transform(treino)

    resultado = preprocessador.transform(previsao)

    assert resultado.shape == (1, transformado_treino.shape[1])
    assert np.isfinite(como_array(resultado)).all()


def test_imputar_ausencias_sem_alterar_entrada(dados_validos: pd.DataFrame) -> None:
    treino = dados_validos[COLUNAS_ATRIBUTOS].copy()
    previsao = treino.iloc[[0]].copy()
    previsao["ProductRelated_Duration"] = np.nan
    previsao["Month"] = None
    previsao["Weekend"] = None
    original = previsao.copy(deep=True)
    preprocessador = criar_preprocessador().fit(treino)

    resultado = preprocessador.transform(previsao)

    assert np.isfinite(como_array(resultado)).all()
    assert_frame_equal(previsao, original)


def test_descartar_target_e_pagevalues(dados_validos: pd.DataFrame) -> None:
    preprocessador = criar_preprocessador().fit(dados_validos)
    esperado = como_array(preprocessador.transform(dados_validos))
    alterado = dados_validos.copy()
    alterado["Revenue"] = ~alterado["Revenue"]
    alterado["PageValues"] = 999999.0

    resultado = como_array(preprocessador.transform(alterado))
    sem_colunas = como_array(
        preprocessador.transform(dados_validos[COLUNAS_ATRIBUTOS])
    )

    np.testing.assert_allclose(resultado, esperado)
    np.testing.assert_allclose(sem_colunas, esperado)


def test_transform_nao_reajusta_escala(dados_validos: pd.DataFrame) -> None:
    treino = dados_validos[COLUNAS_ATRIBUTOS].copy()
    preprocessador = criar_preprocessador().fit(treino)
    amostra = treino.iloc[[0]].copy()
    esperado = como_array(preprocessador.transform(amostra))
    extremo = treino.iloc[[1]].copy()
    extremo["ProductRelated_Duration"] = 1e12

    lote = pd.concat([amostra, extremo], ignore_index=True)
    resultado = como_array(preprocessador.transform(lote))

    np.testing.assert_allclose(resultado[[0]], esperado)