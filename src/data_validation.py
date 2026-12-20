"""Validação dos dados de sessões de navegação."""

import numpy as np
import pandas as pd
from pandas.api.types import is_numeric_dtype

TARGET = "Revenue"

COLUNAS_NUMERICAS = [
    "Administrative",
    "Administrative_Duration",
    "Informational",
    "Informational_Duration",
    "ProductRelated",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
]

COLUNAS_CATEGORICAS = [
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
]

COLUNAS_BOOLEANAS = ["Weekend"]

# PageValues não faz parte dos atributos utilizados neste experimento.
COLUNAS_ATRIBUTOS = [
    *COLUNAS_NUMERICAS,
    *COLUNAS_CATEGORICAS,
    *COLUNAS_BOOLEANAS,
]

MAPEAMENTO_BINARIO = {
    "true": 1,
    "false": 0,
    "1": 1,
    "0": 0,
    "1.0": 1,
    "0.0": 0,
}


def converter_binario(
    serie: pd.Series,
    *,
    permitir_ausentes: bool = False,
) -> pd.Series:
    """Converte booleanos e representações de 0/1 em valores numéricos.

    Args:
        serie: Coluna com valores booleanos, 0/1 ou suas representações textuais.
        permitir_ausentes: Se True, mantém ausências para posterior imputação.

    Returns:
        Série com valores 0/1 e tipo inteiro anulável.

    Raises:
        ValueError: Se houver valores desconhecidos ou ausências não permitidas.
    """
    normalizada = serie.astype("string").str.strip().str.lower()
    convertida = normalizada.map(MAPEAMENTO_BINARIO)

    valores_invalidos = serie.notna() & convertida.isna()

    if valores_invalidos.any():
        valores = serie.loc[valores_invalidos].unique().tolist()
        raise ValueError(
            f"A coluna '{serie.name}' contém valores binários inválidos: {valores}"
        )

    if not permitir_ausentes and serie.isna().any():
        raise ValueError(f"A coluna '{serie.name}' contém valores ausentes.")

    return convertida.astype("Int64")


def validar_dados(
    dados: pd.DataFrame,
    *,
    exigir_target: bool = True,
) -> None:
    """Valida a estrutura e os valores dos dados sem modificá-los.

    Args:
        dados: Dados de treinamento ou de previsão.
        exigir_target: Se True, exige e valida a coluna Revenue.

    Raises:
        ValueError: Se os dados estiverem vazios, tiverem colunas ausentes,
            nomes duplicados ou valores incompatíveis com o contrato.
    """
    _validar_estrutura(dados, exigir_target)
    _validar_numericas(dados)
    _validar_intervalos(dados)
    _validar_categoricas(dados)
    converter_binario(
        dados["Weekend"],
        permitir_ausentes=True,
    )

    if exigir_target:
        converter_binario(dados[TARGET]).astype("int64")


def _validar_estrutura(dados: pd.DataFrame, exigir_target: bool) -> None:
    """Confere presença e unicidade das colunas obrigatórias."""
    if dados.empty:
        raise ValueError("O conjunto de dados está vazio.")

    if dados.columns.duplicated().any():
        raise ValueError("Existem nomes de colunas duplicados.")

    obrigatorias = list(COLUNAS_ATRIBUTOS)

    if exigir_target:
        obrigatorias.append(TARGET)

    ausentes = sorted(set(obrigatorias) - set(dados.columns))

    if ausentes:
        raise ValueError(f"Colunas obrigatórias ausentes: {ausentes}")


def _validar_numericas(dados: pd.DataFrame) -> None:
    """Aceita números finitos não negativos e ausências imputáveis."""
    for coluna in COLUNAS_NUMERICAS:
        serie = dados[coluna]

        if not is_numeric_dtype(serie):
            raise ValueError(f"A coluna '{coluna}' deve possuir tipo numérico.")

        valores = serie.dropna().to_numpy(dtype=float)

        if not np.isfinite(valores).all():
            raise ValueError(f"A coluna '{coluna}' contém valores infinitos.")

        if (valores < 0).any():
            raise ValueError(f"A coluna '{coluna}' contém valores negativos.")


def _validar_intervalos(dados: pd.DataFrame) -> None:
    """Limita taxas e proximidade de datas especiais ao intervalo unitário."""
    for coluna in ["BounceRates", "ExitRates", "SpecialDay"]:
        if dados[coluna].dropna().gt(1).any():
            raise ValueError(f"A coluna '{coluna}' deve conter valores entre 0 e 1.")


def _validar_categoricas(dados: pd.DataFrame) -> None:
    """Rejeita categorias compostas apenas por espaços."""
    for coluna in COLUNAS_CATEGORICAS:
        valores = dados[coluna].dropna().astype("string")

        if valores.str.strip().eq("").any():
            raise ValueError(f"A coluna '{coluna}' contém categorias vazias.")
