"""Treina e avalia classificadores de compra por sessão."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from .dataset_split import SEMENTE
from .preprocessing import criar_preprocessador

MODELOS = ("logistic_regression", "random_forest")
LIMIAR = 0.50


def treinar_baseline(
    X: pd.DataFrame,
    y: pd.Series,
    *,
    semente: int = SEMENTE,
    modelo: str = "logistic_regression",
) -> Pipeline:
    """Ajusta o pré-processamento e o classificador selecionado juntos."""
    estimadores = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=semente),
        "random_forest": RandomForestClassifier(
            n_estimators=200, min_samples_leaf=2, random_state=semente, n_jobs=1
        ),
    }
    if modelo not in estimadores:
        raise ValueError(f"Modelo desconhecido: {modelo}")
    pipeline = Pipeline(
        [
            ("preprocessamento", criar_preprocessador()),
            ("modelo", estimadores[modelo]),
        ]
    )
    return pipeline.fit(X, y)


def avaliar_baseline(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series
) -> dict[str, float | list[list[int]]]:
    """Calcula métricas para a classe compra com limiar fixo."""
    coluna_positiva = list(pipeline.classes_).index(1)
    probabilidades = pipeline.predict_proba(X)[:, coluna_positiva]
    previsoes = (probabilidades >= LIMIAR).astype(int)
    return {
        "average_precision": float(average_precision_score(y, probabilidades)),
        "referencia_ap_constante": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, probabilidades)),
        "precision": float(precision_score(y, previsoes, zero_division=0)),
        "recall": float(recall_score(y, previsoes, zero_division=0)),
        "f1": float(f1_score(y, previsoes, zero_division=0)),
        "accuracy": float(accuracy_score(y, previsoes)),
        "matriz_confusao": confusion_matrix(y, previsoes, labels=[0, 1]).tolist(),
    }
