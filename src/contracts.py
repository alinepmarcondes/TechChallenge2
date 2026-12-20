"""Tipos compartilhados pelas etapas do pipeline e pelo MLflow."""

from typing import NotRequired, TypedDict

import numpy as np
from numpy.typing import NDArray

type Indices = NDArray[np.intp]
type Fold = tuple[Indices, Indices]
type Folds = tuple[str, list[Fold]]


class DadosComuns(TypedDict):
    """Campos compartilhados pelo split e pelo relatório de treino."""

    dataset_sha256: str
    semente: int
    estrategia_split: str
    atributos: list[str]
    fracao_teste_planejada: NotRequired[float]
    excluidas: NotRequired[list[str]]
    particoes: NotRequired[dict[str, dict[str, int]]]


class Metadados(DadosComuns):
    """Posições originais disponíveis durante a preparação."""

    posicoes: NotRequired[dict[str, list[int]]]


class Validacao(TypedDict):
    """Average Precision calculada somente no desenvolvimento."""

    estrategia: str
    average_precision_por_fold: list[float]
    average_precision_media: float
    average_precision_desvio: float
    referencia_ap_constante: float


class Execucao(TypedDict):
    """Referências da execução rastreada."""

    run_id: str
    model_uri: str
    folds_sha256: str


class Relatorio(DadosComuns):
    """Resultados locais e campos opcionais de teste e tracking."""

    modelo: str
    validacao: Validacao
    versoes: dict[str, str]
    limiar: float
    parametros_modelo: dict[str, object]
    metricas_teste: NotRequired[dict[str, float | list[list[int]]]]
    mlflow: NotRequired[Execucao]
