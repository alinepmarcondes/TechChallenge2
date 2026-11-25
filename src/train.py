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


def validar_baseline(
    pipeline: Pipeline, X: pd.DataFrame, y: pd.Series, semente: int
) -> dict:
    """Avalia AP em cinco folds, mantendo perfis repetidos juntos."""
    grupos = pd.util.hash_pandas_object(X, index=False)
    if grupos.duplicated().any():
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=semente)
        grupos_cv = grupos
    else:
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=semente)
        grupos_cv = None
    ap = cross_val_score(
        pipeline, X, y, groups=grupos_cv, cv=cv,
        scoring="average_precision", error_score="raise",
    )
    return {
        "estrategia": type(cv).__name__,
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
) -> dict:
    """Treina, registra a validação e salva o pipeline completo.

    A avaliação do teste ocorre somente quando seu DataFrame é fornecido.
    """
    atributos = metadados["atributos"]
    X, y = desenvolvimento.loc[:, atributos], desenvolvimento[TARGET]
    semente = metadados["semente"]
    pipeline = treinar_baseline(X, y, semente=semente)
    relatorio = {chave: valor for chave, valor in metadados.items() if chave != "posicoes"}
    relatorio.update({
        "validacao": validar_baseline(pipeline, X, y, semente),
        "versoes": {"pandas": pd.__version__, "scikit_learn": sklearn.__version__},
        "limiar": LIMIAR,
        "parametros_modelo": pipeline.named_steps["modelo"].get_params(),
    })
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
    args = parser.parse_args()
    metadados = json.loads((args.dados / "split.json").read_text(encoding="utf-8"))
    desenvolvimento = joblib.load(args.dados / "desenvolvimento.joblib")
    teste = joblib.load(args.dados / "teste.joblib") if args.avaliar_teste else None
    executar_treinamento(desenvolvimento, metadados, args.saida, teste)
    print(f"Pipeline e relatório salvos em {args.saida}")


if __name__ == "__main__":
    main()