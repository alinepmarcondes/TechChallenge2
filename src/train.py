"""Treina o baseline a partir das partições produzidas pelo primeiro estágio."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path
from typing import cast

import joblib
import pandas as pd
import sklearn
from sklearn.model_selection import (
    StratifiedGroupKFold,
    StratifiedKFold,
    cross_val_score,
)
from sklearn.pipeline import Pipeline

from . import tracking
from .contracts import Folds, Metadados, Relatorio, Validacao
from .data_validation import TARGET
from .model_trainer import LIMIAR, MODELOS, avaliar_baseline, treinar_baseline


def criar_folds(X: pd.DataFrame, y: pd.Series, semente: int) -> Folds:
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
    folds: Folds | None = None,
) -> Validacao:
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
    metadados: Metadados,
    saida: Path,
    teste: pd.DataFrame | None = None,
    *,
    modelo: str = "logistic_regression",
    folds: Folds | None = None,
    registrar_mlflow: bool = False,
) -> Relatorio:
    """Executa o treino com tracking opcional, preservando os argumentos antigos."""
    X = desenvolvimento.loc[:, metadados["atributos"]]
    y = desenvolvimento[TARGET]
    semente = metadados["semente"]
    folds = folds or criar_folds(X, y, semente)
    contexto = tracking.iniciar_run(modelo) if registrar_mlflow else nullcontext()
    with contexto as run:
        pipeline = treinar_baseline(X, y, semente=semente, modelo=modelo)
        validacao = validar_baseline(pipeline, X, y, semente, folds)
        relatorio = _montar_relatorio(pipeline, modelo, metadados, validacao, teste)
        if run is not None:
            relatorio["mlflow"] = tracking.registrar_execucao(
                run.info.run_id, pipeline, X.head(5), metadados, folds, relatorio
            )
        _salvar_resultados(saida, pipeline, relatorio)
    return relatorio


def _montar_relatorio(
    pipeline: Pipeline,
    modelo: str,
    metadados: Metadados,
    validacao: Validacao,
    teste: pd.DataFrame | None,
) -> Relatorio:
    """Inclui métricas de teste apenas quando a partição foi solicitada."""
    campos = dict(metadados)
    campos.pop("posicoes", None)
    relatorio = cast(
        Relatorio,
        {
            **campos,
            "validacao": validacao,
            "modelo": modelo,
            "versoes": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__},
            "limiar": LIMIAR,
            "parametros_modelo": pipeline.named_steps["modelo"].get_params(),
        },
    )
    if teste is not None:
        relatorio["metricas_teste"] = avaliar_baseline(
            pipeline, teste.loc[:, metadados["atributos"]], teste[TARGET]
        )
    return relatorio


def _salvar_resultados(saida: Path, pipeline: Pipeline, relatorio: Relatorio) -> None:
    """Persiste uma única versão do relatório local e no tracking."""
    saida.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, saida / "baseline.joblib")
    (saida / "metricas.json").write_text(
        json.dumps(relatorio, indent=2) + "\n", encoding="utf-8"
    )
    if "mlflow" in relatorio:
        tracking.registrar_relatorio(saida / "metricas.json")


def carregar_desenvolvimento(dados: Path) -> tuple[pd.DataFrame, Metadados]:
    """Lê apenas os dados de desenvolvimento e as informações do split."""
    metadados = json.loads((dados / "split.json").read_text(encoding="utf-8"))
    return joblib.load(dados / "desenvolvimento.joblib"), metadados


def _argumentos() -> argparse.Namespace:
    """Interpreta os parâmetros de treinamento."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dados", type=Path, required=True)
    parser.add_argument("--saida", type=Path, required=True)
    parser.add_argument("--avaliar-teste", action="store_true")
    parser.add_argument(
        "--modelo",
        choices=MODELOS,
        default="logistic_regression",
    )
    parser.add_argument("--mlflow", action="store_true", help="Ativa o tracking")
    return parser.parse_args()


def main() -> None:
    """Treina a partir das partições preparadas."""
    args = _argumentos()
    desenvolvimento, metadados = carregar_desenvolvimento(args.dados)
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
