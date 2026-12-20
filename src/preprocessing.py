"""Construção do pré-processamento dos atributos de navegação."""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    FunctionTransformer,
    OneHotEncoder,
    StandardScaler,
)

from .data_validation import (
    COLUNAS_BOOLEANAS,
    COLUNAS_CATEGORICAS,
    COLUNAS_NUMERICAS,
    converter_binario,
)


def converter_categoricas(dados: pd.DataFrame) -> np.ndarray:
    """Converte categorias em texto, preservando ausências como np.nan.

    Códigos numéricos são tratados como categorias, sem relação de ordem.
    """
    resultado = dados.astype("string").to_numpy(
        dtype=object,
        na_value=np.nan,
    )
    return resultado


def converter_booleanas(dados: pd.DataFrame) -> np.ndarray:
    """Converte atributos booleanos em 0/1, preservando ausências."""
    resultado = pd.DataFrame(index=dados.index)

    for coluna in dados.columns:
        resultado[coluna] = converter_binario(
            dados[coluna],
            permitir_ausentes=True,
        )

    return resultado.to_numpy(dtype=float, na_value=np.nan)


def _imputar(estrategia: str, valor: str | None = None) -> SimpleImputer:
    """Preserva inclusive colunas completamente ausentes em um fold."""
    return SimpleImputer(
        strategy=estrategia, fill_value=valor, keep_empty_features=True
    )


def _pipeline_numerico() -> Pipeline:
    """Imputa pela mediana e padroniza os atributos."""
    return Pipeline([("imputacao", _imputar("median")), ("escala", StandardScaler())])


def _pipeline_categorico() -> Pipeline:
    """Codifica categorias e aceita valores inéditos na inferência."""
    return Pipeline(
        [
            ("conversao", FunctionTransformer(converter_categoricas)),
            ("imputacao", _imputar("constant", "__AUSENTE__")),
            ("codificacao", OneHotEncoder(handle_unknown="ignore")),
        ]
    )


def _pipeline_booleano() -> Pipeline:
    """Converte valores binários e imputa pela moda."""
    return Pipeline(
        [
            ("conversao", FunctionTransformer(converter_booleanas)),
            ("imputacao", _imputar("most_frequent")),
        ]
    )


def criar_preprocessador() -> ColumnTransformer:
    """Cria o pré-processador sem ajustá-lo aos dados.

    Returns:
        Transformador com imputação, escala das numéricas e codificação
        das categóricas. Colunas não declaradas são descartadas.

    Notes:
        O ajuste deve ocorrer apenas no treinamento. Em validação cruzada,
        este transformador deve integrar o Pipeline do modelo.
    """
    return ColumnTransformer(
        [
            ("numericas", _pipeline_numerico(), COLUNAS_NUMERICAS),
            ("categoricas", _pipeline_categorico(), COLUNAS_CATEGORICAS),
            ("booleanas", _pipeline_booleano(), COLUNAS_BOOLEANAS),
        ],
        remainder="drop",
    )
