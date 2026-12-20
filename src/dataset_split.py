"""Divide as sessões preservando perfis idênticos na mesma partição."""

import numpy as np
import pandas as pd
from numpy.typing import NDArray
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SEMENTE = 42
FRACAO_TESTE = 0.20
# A ordem afeta os hashes e deve acompanhar o notebook de EDA.
ORDEM_EDA = (
    "Administrative",
    "Informational",
    "ProductRelated",
    "Administrative_Duration",
    "Informational_Duration",
    "ProductRelated_Duration",
    "BounceRates",
    "ExitRates",
    "SpecialDay",
    "Month",
    "OperatingSystems",
    "Browser",
    "Region",
    "TrafficType",
    "VisitorType",
    "Weekend",
)


def dividir_sessoes(
    X: pd.DataFrame, y: pd.Series, *, semente: int = SEMENTE
) -> tuple[NDArray[np.intp], NDArray[np.intp], str]:
    """Retorna posições de desenvolvimento e teste com a estratégia usada."""
    grupos = pd.util.hash_pandas_object(X, index=False)
    if grupos.duplicated().any():
        divisor = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semente)
        desenvolvimento, teste = next(divisor.split(X, y, grupos))
        estrategia = "stratified_group_kfold_fold_0"
    else:
        desenvolvimento, teste = train_test_split(
            np.arange(len(X)), test_size=FRACAO_TESTE, stratify=y, random_state=semente
        )
        estrategia = "train_test_split_estratificado"

    if any(y.iloc[indices].nunique() != 2 for indices in (desenvolvimento, teste)):
        raise ValueError("A divisão precisa incluir as duas classes em cada partição.")
    if set(grupos.iloc[desenvolvimento]) & set(grupos.iloc[teste]):
        raise ValueError("Há perfis idênticos nas duas partições.")
    return desenvolvimento, teste, estrategia
