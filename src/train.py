"""Treina o baseline a partir das partições produzidas pelo primeiro estágio."""

import argparse
import json
from pathlib import Path

import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from .data_validation import TARGET
from .model_trainer import LIMIAR, avaliar_baseline, treinar_baseline


def criar_folds(X: pd.DataFrame, y: pd.Series, semente: int) -> tuple[str, list]:
    """Materializa folds para compartilhar as mesmas posições entre candidatos."""
    grupos = pd.util.hash_pandas_object(X, index=False)
    if grupos.duplicated().any():
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semente)
        particoes = list(cv.split(X, y, grupos))
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
        particoes = list(cv.split(X, y))
    for treino, validacao in particoes:
        if y.iloc[treino].nunique() != 2 or y.iloc[validacao].nunique() != 2:
            raise ValueError("Cada fold deve conter as duas classes.")
    return type(cv).__name__, particoes


def validar_baseline(
    pipeline: Pipeline,
    X: pd.DataFrame,
    y: pd.Series,
    semente: int,
    folds: tuple[str, list] | None = None,
) -> dict:
    """Avalia AP em cinco folds, mantendo perfis repetidos juntos."""
    estrategia, particoes = folds or criar_folds(X, y, semente)
    ap = cross_val_score(
        pipeline,
        X,
        y,
        cv=particoes,
        scoring="average_precision",
        error_score="raise",
    )
    return {
        "estrategia": estrategia,
        "average_precision_por_fold": ap.tolist(),
        "average_precision_media": float(ap.mean()),
        "average_precision_desvio": float(ap.std()),
        "referencia_ap_constante": float(y.mean()),
    }


def executar_treinamento(
    desenvolvimento: pd.DataFrame,
    metadados: dict,
    saida: Path,
    teste: pd.DataFrame | None = None,
    *,
    modelo: str = "logistic_regression",
    folds: tuple[str, list] | None = None,
    registrar_mlflow: bool = False,
) -> dict:
    """Executa o treino com tracking opcional, preservando os argumentos antigos."""
    if not registrar_mlflow:
        return _treinar(desenvolvimento, metadados, saida, teste, modelo, folds)
    from .tracking import executar_com_tracking

    return executar_com_tracking(
        desenvolvimento, metadados, saida, teste, modelo, folds
    )


def _treinar(
    desenvolvimento: pd.DataFrame,
    metadados: dict,
    saida: Path,
    teste: pd.DataFrame | None,
    modelo: str,
    folds: tuple[str, list] | None,
) -> dict:
    """Treina, registra a validação e salva o pipeline completo.

    A avaliação do teste ocorre somente quando seu DataFrame é fornecido.
    """
    atributos = metadados["atributos"]
    X, y = desenvolvimento.loc[:, atributos], desenvolvimento[TARGET]
    semente = metadados["semente"]
    pipeline = treinar_baseline(X, y, semente=semente, modelo=modelo)
    relatorio = {
        chave: valor for chave, valor in metadados.items() if chave != "posicoes"
    }
    relatorio.update(
        {
            "validacao": validar_baseline(pipeline, X, y, semente, folds),
            "modelo": modelo,
            "versoes": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__},
            "limiar": LIMIAR,
            "parametros_modelo": pipeline.named_steps["modelo"].get_params(),
        }
    )
    if teste is not None:
        relatorio["metricas_teste"] = avaliar_baseline(
            pipeline, teste.loc[:, atributos], teste[TARGET]
        )
    saida.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, saida / "baseline.joblib")
    (saida / "metricas.json").write_text(
        json.dumps(relatorio, indent=2) + "\n", encoding="utf-8"
    )
    return relatorio


def main() -> None:
    """Carrega partições produzidas localmente e executa o treinamento."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--avaliar-teste", action="store_true")
    parser.add_argument(
        "--modelo",
        choices=["logistic_regression", "random_forest"],
        default="logistic_regression",
    )
    parser.add_argument("--mlflow", action="store_true", help="Ativa o tracking")
    args = parser.parse_args()
    metadados = json.loads((args.dados / "split.json").read_text(encoding="utf-8"))
    desenvolvimento = joblib.load(args.dados / "desenvolvimento.joblib")
    teste = joblib.load(args.dados / "teste.joblib") if args.avaliar_teste else None
    executar_treinamento(
        desenvolvimento,
        metadados,
        args.saida,
        teste,
        modelo=args.modelo,
        registrar_mlflow=args.mlflow,
    )
    print(f"Pipeline e relatório salvos em {args.saida}")


if __name__ == "__main__":
    main()
