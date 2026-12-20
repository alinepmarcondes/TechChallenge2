"""Testes do contrato dos dados e da conversão binária."""

import numpy as np
import pandas as pd
import pytest
from pandas.testing import assert_frame_equal, assert_series_equal

from src.data_validation import converter_binario, validar_dados


@pytest.mark.parametrize(
    "valores",
    [
        [True, False],
        [1, 0],
        [1.0, 0.0],
        [" TRUE ", "false"],
        ["1", "0"],
    ],
)
def test_converter_representacoes_binarias(valores: list) -> None:
    serie = pd.Series(valores, name="Revenue")
    esperado = pd.Series([1, 0], dtype="Int64", name="Revenue")

    assert_series_equal(converter_binario(serie), esperado)


@pytest.mark.parametrize("valor", [2, -1, "sim", "", None, np.nan])
def test_rejeitar_target_invalido(valor: object) -> None:
    with pytest.raises(ValueError):
        converter_binario(pd.Series([True, valor], name="Revenue"))


def test_preservar_ausencia_quando_permitida() -> None:
    serie = pd.Series([True, None, False], name="Weekend")
    esperado = pd.Series([1, pd.NA, 0], dtype="Int64", name="Weekend")

    resultado = converter_binario(serie, permitir_ausentes=True)

    assert_series_equal(resultado, esperado)


def test_ausencias_permitidas_nao_aceitam_valor_desconhecido() -> None:
    with pytest.raises(ValueError):
        converter_binario(pd.Series([None, "sim"]), permitir_ausentes=True)


def test_validar_sem_modificar_original(dados_validos: pd.DataFrame) -> None:
    original = dados_validos.copy(deep=True)

    validar_dados(dados_validos)

    assert_frame_equal(dados_validos, original)


@pytest.mark.parametrize("coluna", ["Revenue", "Month", "ProductRelated"])
def test_rejeitar_coluna_obrigatoria_ausente(
    dados_validos: pd.DataFrame, coluna: str
) -> None:
    with pytest.raises(ValueError):
        validar_dados(dados_validos.drop(columns=coluna))


def test_validar_previsao_sem_target(dados_validos: pd.DataFrame) -> None:
    validar_dados(dados_validos.drop(columns="Revenue"), exigir_target=False)


def test_rejeitar_dataset_vazio(dados_validos: pd.DataFrame) -> None:
    with pytest.raises(ValueError):
        validar_dados(dados_validos.iloc[:0])


def test_rejeitar_nomes_duplicados(dados_validos: pd.DataFrame) -> None:
    dados = pd.concat([dados_validos, dados_validos[["Month"]]], axis=1)

    with pytest.raises(ValueError):
        validar_dados(dados)


@pytest.mark.parametrize(
    ("coluna", "valor"),
    [
        ("Administrative", -1),
        ("ProductRelated_Duration", -1.0),
        ("ProductRelated_Duration", np.inf),
        ("BounceRates", 1.1),
        ("ExitRates", -0.1),
        ("SpecialDay", 1.1),
        ("Month", "   "),
        ("Weekend", "sim"),
        ("Revenue", None),
        ("Revenue", 2),
    ],
)
def test_rejeitar_valores_invalidos(
    dados_validos: pd.DataFrame, coluna: str, valor: object
) -> None:
    dados = dados_validos.copy()
    # object permite inserir o valor inválido sem erro de atribuição do pandas.
    dados[coluna] = dados[coluna].astype(object)
    dados.loc[0, coluna] = valor
    if coluna in {
        "Administrative",
        "ProductRelated_Duration",
        "BounceRates",
        "ExitRates",
        "SpecialDay",
    }:
        dados[coluna] = pd.to_numeric(dados[coluna])

    with pytest.raises(ValueError):
        validar_dados(dados)


def test_rejeitar_coluna_numerica_com_texto(dados_validos: pd.DataFrame) -> None:
    dados_validos["Administrative"] = ["invalido", "2", "1"]

    with pytest.raises(ValueError):
        validar_dados(dados_validos)


def test_aceitar_ausencias_nos_atributos(dados_validos: pd.DataFrame) -> None:
    dados_validos.loc[0, "ProductRelated_Duration"] = np.nan
    dados_validos.loc[0, "Month"] = None
    dados_validos["Weekend"] = pd.Series([None, True, False], dtype=object)

    validar_dados(dados_validos)
